"""Gymnasium environment; observations never contain future demand."""
import gymnasium as gym
import numpy as np
from .model import ACTIVE, SLEEPING, WAKING, Network, generate_traffic


class CellularEnergyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config, seed_start=1000):
        super().__init__()
        self.config = config
        self.network = Network(config["network"])
        self.seed_start = seed_start
        self.episode_index = 0
        self.action_space = gym.spaces.Discrete(15)
        # Seven values each for offered demand, utilization, state, wake and dwell,
        # plus cyclic time. State is encoded as 0, 0.5 or 1.
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(37,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = self.seed_start + self.episode_index
            self.episode_index += 1
        self.trace_seed = int(seed)
        self.traffic, self.traffic_metadata = generate_traffic(self.network, self.config["traffic"], self.trace_seed, return_metadata=True)
        self.network.reset()
        self.t = 0
        self.last_allocation = self.network.allocate(self.traffic[0])
        return self._observation(), {"trace_seed": self.trace_seed}

    def _observation(self):
        net = self.network
        demand = self.traffic[min(self.t, len(self.traffic) - 1)]
        region_demand = np.bincount(net.regions, weights=demand, minlength=7)
        max_dwell = max(net.config["min_active_steps"], net.config["min_sleep_steps"], 1)
        max_wake = max(net.config["wake_delay_steps"], 1)
        phase = 2 * np.pi * self.t / len(self.traffic)
        obs = np.concatenate((region_demand / net.config["capacity_mbps"], self.last_allocation.loads / net.config["capacity_mbps"], net.state / 2, net.wake_remaining / max_wake, net.dwell / max_dwell, [np.sin(phase), np.cos(phase)]))
        return np.clip(obs, -1, 1).astype(np.float32)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        net, demand = self.network, self.traffic[self.t]
        switch, rejected = net.apply_action(int(action), demand)
        allocation = net.allocate(demand)
        net.loads = allocation.loads
        energy = net.energy_wh(allocation.loads, switch)
        offered = float(demand.sum())
        served = float(allocation.served.sum())
        coverage = float(allocation.covered.mean())
        reference = 7 * (net.config["idle_w"] + net.config["load_w"]) * net.config["interval_hours"]
        weights = self.config["reward"]
        reward = -(weights["energy"] * energy / reference + weights["unmet"] * (offered - served) / max(offered, 1e-12) + weights["coverage"] * (1 - coverage) + weights["switching"] * switch)
        region_offered = np.bincount(net.regions, weights=demand, minlength=7)
        region_served = np.bincount(net.regions, weights=allocation.served, minlength=7)
        info = {"energy_wh": energy, "offered": offered, "served": served, "coverage": coverage, "demand_weighted_coverage": float(demand[allocation.covered].sum() / max(offered, 1e-12)), "switches": switch, "rejected_sleep": rejected, "active": int((net.state == ACTIVE).sum()), "waking": int((net.state == WAKING).sum()), "region_offered": region_offered, "region_served": region_served}
        self.last_allocation = allocation
        net.advance_timers()
        self.t += 1
        terminated = self.t == len(self.traffic)
        return self._observation(), float(reward), terminated, False, info
