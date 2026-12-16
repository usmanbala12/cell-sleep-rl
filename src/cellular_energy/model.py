"""Topology, synthetic demand, allocation, and station transitions."""
from dataclasses import dataclass
import numpy as np

ACTIVE, SLEEPING, WAKING = 0, 1, 2


@dataclass
class Allocation:
    loads: np.ndarray
    served: np.ndarray
    covered: np.ndarray


class Network:
    def __init__(self, config):
        self.config = config
        n = config["grid_size"]
        half = config["area_km"] / 2
        axis = np.linspace(-half + half / n, half - half / n, n)
        self.points = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        angles = np.arange(6) * np.pi / 3
        self.stations = np.vstack(([0.0, 0.0], config["ring_radius_km"] * np.column_stack((np.cos(angles), np.sin(angles)))))
        distances = np.linalg.norm(self.points[:, None, :] - self.stations[None, :, :], axis=2)
        self.coverage = distances <= config["coverage_radius_km"]
        if not np.all(self.coverage.any(axis=1)):
            raise ValueError("The all-on topology must cover every demand cell")
        self.regions = np.argmin(distances, axis=1)
        # Group cells with the same coverage and region; allocation is exact for
        # these interchangeable cells and remains attributable to each region.
        keys = np.column_stack((self.coverage, self.regions))
        _, self.group_index = np.unique(keys, axis=0, return_inverse=True)
        self.group_coverage = np.array([self.coverage[np.flatnonzero(self.group_index == i)[0]] for i in range(self.group_index.max() + 1)])
        self.order = np.argsort(self.group_coverage.sum(axis=1), kind="stable")
        self.reset()

    def reset(self):
        self.state = np.full(7, ACTIVE, dtype=np.int8)
        self.dwell = np.full(7, self.config["min_active_steps"], dtype=int)
        self.wake_remaining = np.zeros(7, dtype=int)
        self.loads = np.zeros(7)

    def allocate(self, demand, active=None):
        active = self.state == ACTIVE if active is None else np.asarray(active, dtype=bool)
        group_demand = np.bincount(self.group_index, weights=demand, minlength=len(self.group_coverage))
        remaining = np.full(7, self.config["capacity_mbps"]) * active
        group_served = np.zeros_like(group_demand)
        loads = np.zeros(7)
        for group in self.order:
            left = group_demand[group]
            candidates = np.flatnonzero(self.group_coverage[group] & active)
            # Prefer the station with most remaining capacity to balance load.
            for station in candidates[np.argsort(-remaining[candidates], kind="stable")]:
                amount = min(left, remaining[station])
                remaining[station] -= amount
                loads[station] += amount
                left -= amount
                if left <= 1e-12:
                    break
            group_served[group] = group_demand[group] - left
        ratios = np.divide(group_served, group_demand, out=np.zeros_like(group_demand), where=group_demand > 0)
        return Allocation(loads, demand * ratios[self.group_index], (self.coverage & active).any(axis=1))

    def apply_action(self, action, demand):
        """Apply at most one action; return (switch, rejected sleep)."""
        if action == 0:
            return 0, 0
        i = (action - 1) % 7
        if action <= 7:
            if self.state[i] != ACTIVE or self.dwell[i] < self.config["min_active_steps"]:
                return 0, 1
            candidate = self.state == ACTIVE
            candidate[i] = False
            if not (self.coverage & candidate).any(axis=1).all():
                return 0, 1
            projected = self.allocate(demand * self.config["safety_capacity_margin"], candidate)
            if projected.served.sum() + 1e-8 < demand.sum() * self.config["safety_capacity_margin"]:
                return 0, 1
            self.state[i], self.dwell[i] = SLEEPING, 0
            return 1, 0
        if self.state[i] != SLEEPING or self.dwell[i] < self.config["min_sleep_steps"]:
            return 0, 0
        self.state[i], self.dwell[i] = WAKING, 0
        self.wake_remaining[i] = self.config["wake_delay_steps"]
        if self.wake_remaining[i] == 0:
            self.state[i] = ACTIVE
        return 1, 0

    def advance_timers(self):
        self.dwell += 1
        waking = self.state == WAKING
        self.wake_remaining[waking] -= 1
        ready = waking & (self.wake_remaining <= 0)
        self.state[ready] = ACTIVE
        self.dwell[ready] = 0

    def energy_wh(self, loads, switches):
        c = self.config
        active_power = c["idle_w"] + c["load_w"] * loads / c["capacity_mbps"]
        watts = np.where(self.state == ACTIVE, active_power, np.where(self.state == SLEEPING, c["sleep_w"], c["wake_w"]))
        return float(watts.sum() * c["interval_hours"] + switches * c["transition_wh"])


def generate_traffic(network, config, seed, *, return_metadata=False):
    rng = np.random.default_rng(seed)
    steps = config["steps"]
    hours = np.arange(steps) * 24 / steps
    p = network.points
    business_weight = 1 / (1 + np.exp(-4 * p[:, 0]))
    business = 0.22 + 0.78 * np.exp(-0.5 * ((hours - 13) / 3.8) ** 2)
    residential = 0.25 + 0.75 * np.exp(-0.5 * ((hours - 20) / 3.8) ** 2)
    spatial = rng.uniform(0.75, 1.25, len(p)) * (1 + 0.3 * np.exp(-np.sum(p*p, axis=1) / 0.4))
    profiles = business[:, None] * business_weight + residential[:, None] * (1 - business_weight)
    demand = config["peak_total_mbps"] * profiles * spatial / spatial.sum()
    demand *= rng.uniform(0.85, 1.15) * rng.lognormal(-0.5 * 0.06**2, 0.06, demand.shape)
    metadata = {"surge_start": None, "surge_end": None, "surge_region": None, "surge_multiplier": None}
    if rng.random() < config["surge_probability"]:
        region = int(rng.integers(0, 7))
        start = int(rng.integers(12, max(13, steps - 12)))
        multiplier = config.get("surge_multiplier")
        if multiplier is None:
            multiplier = rng.uniform(1.25, 2.0)
        end = min(steps, start + 6)
        demand[start:end, network.regions == region] *= multiplier
        metadata = {"surge_start": start, "surge_end": end, "surge_region": region, "surge_multiplier": float(multiplier)}
    demand = demand.astype(np.float64)
    return (demand, metadata) if return_metadata else demand
