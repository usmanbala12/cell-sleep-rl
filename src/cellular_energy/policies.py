"""Policies operate on the same environment and receive current demand only."""
import numpy as np
from .model import ACTIVE, SLEEPING


def always_on(env, observation):
    return 0


def threshold_policy(sleep_threshold, wake_threshold):
    def choose(env, observation):
        net = env.network
        demand = env.traffic[env.t]
        current = net.allocate(demand)
        regions = np.bincount(net.regions, weights=demand, minlength=7)
        # Wake if demand is unmet or the region itself exceeds its wake trigger.
        sleeping = np.flatnonzero((net.state == SLEEPING) & (net.dwell >= net.config["min_sleep_steps"]))
        if len(sleeping):
            candidates = sorted(sleeping, key=lambda i: -regions[i])
            for i in candidates:
                if current.served.sum() < demand.sum() * 0.99 or regions[i] / net.config["capacity_mbps"] >= wake_threshold:
                    return int(8 + i)
        eligible = np.flatnonzero((net.state == ACTIVE) & (net.dwell >= net.config["min_active_steps"]))
        for i in sorted(eligible, key=lambda j: regions[j]):
            if regions[i] / net.config["capacity_mbps"] >= sleep_threshold:
                continue
            active = net.state == ACTIVE
            active[i] = False
            if not (net.coverage & active).any(axis=1).all():
                continue
            projected_demand = demand * net.config["safety_capacity_margin"]
            if net.allocate(projected_demand, active).served.sum() + 1e-8 >= projected_demand.sum():
                return int(1 + i)
        return 0
    return choose
