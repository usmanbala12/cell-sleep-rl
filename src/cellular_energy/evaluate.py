"""Paired episode evaluation and validation-only threshold selection."""
import time
import numpy as np
from .env import CellularEnergyEnv
from .policies import threshold_policy


def evaluate_episode(config, seed, policy, name):
    env = CellularEnergyEnv(config)
    obs, _ = env.reset(seed=seed)
    rows = []
    latency = []
    done = False
    while not done:
        start = time.perf_counter()
        action = policy(env, obs)
        latency.append((time.perf_counter() - start) * 1000)
        obs, _, done, _, info = env.step(int(action))
        rows.append(info)
    offered = sum(x["offered"] for x in rows)
    served = sum(x["served"] for x in rows)
    regional_offered = np.sum([x["region_offered"] for x in rows], axis=0)
    regional_served = np.sum([x["region_served"] for x in rows], axis=0)
    result = {"policy": name, "seed": seed, "energy_kwh": sum(x["energy_wh"] for x in rows) / 1000, "satisfaction": served / offered, "coverage": np.mean([x["coverage"] for x in rows]), "demand_weighted_coverage": np.mean([x["demand_weighted_coverage"] for x in rows]), "worst_region_satisfaction": float(np.min(np.divide(regional_served, regional_offered, out=np.ones(7), where=regional_offered > 0))), "violation_fraction": np.mean([x["served"] < 0.99 * x["offered"] for x in rows]), "switches": sum(x["switches"] for x in rows), "rejected_sleep": sum(x["rejected_sleep"] for x in rows), "waking_intervals": sum(x["waking"] for x in rows), "latency_median_ms": float(np.median(latency)), "latency_p95_ms": float(np.percentile(latency, 95))}
    return result, rows


def score(results):
    satisfaction = np.mean([r["satisfaction"] for r in results])
    energy = np.mean([r["energy_kwh"] for r in results])
    # Prefer feasible configurations; if none are feasible, maximize service.
    return (satisfaction >= 0.99, -energy if satisfaction >= 0.99 else satisfaction)


def tune_threshold(config):
    candidates = [(0.2, 0.6), (0.3, 0.6), (0.4, 0.8), (0.6, 0.8)]
    scored = []
    for sleep, wake in candidates:
        results = [evaluate_episode(config, seed, threshold_policy(sleep, wake), "threshold")[0] for seed in config["experiment"]["validation_seeds"]]
        scored.append((score(results), sleep, wake))
    _, sleep, wake = max(scored)
    return sleep, wake
