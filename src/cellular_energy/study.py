"""Paired normal/surge baseline study and independent allocation audit."""
import copy
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from .evaluate import evaluate_episode, score
from .model import Network, generate_traffic
from .oracle import maximum_flow_allocation
from .policies import always_on, threshold_policy


def scenario_config(config, increase):
    result = copy.deepcopy(config)
    result["traffic"]["surge_probability"] = float(increase > 0)
    result["traffic"]["surge_multiplier"] = 1.0 + increase
    return result


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _bounds(values, rng, repetitions):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def audit_allocator(config, study, out):
    rng = np.random.default_rng(study["oracle_seed"])
    net = Network(config["network"])
    traces = [generate_traffic(net, scenario_config(config, 1.0)["traffic"], int(seed)) for seed in study["test_seeds"]]
    rows = []
    for sample in range(study["oracle_samples"]):
        trace_index = int(rng.integers(len(traces)))
        step = int(rng.integers(len(traces[trace_index])))
        demand = traces[trace_index][step]
        # Include all-on and varied sleeping configurations, even infeasible ones.
        active = np.ones(7, dtype=bool) if sample % 4 == 0 else rng.random(7) < rng.uniform(0.35, 1.0)
        greedy = net.allocate(demand, active)
        optimal, _, _ = maximum_flow_allocation(net, demand, active)
        gap = max(0.0, optimal - greedy.served.sum())
        rows.append({"sample": sample, "seed": study["test_seeds"][trace_index], "step": step, "active_mask": "".join(str(int(x)) for x in active), "offered_mbps": float(demand.sum()), "greedy_served_mbps": float(greedy.served.sum()), "oracle_served_mbps": optimal, "gap_mbps": gap})
    _write_csv(out / "allocator_audit.csv", rows)
    return {"samples": len(rows), "positive_gap_samples": int(sum(r["gap_mbps"] > 1e-7 for r in rows)), "max_gap_mbps": max(r["gap_mbps"] for r in rows), "mean_gap_mbps": float(np.mean([r["gap_mbps"] for r in rows]))}


def run_study(config, study_path, output):
    study = yaml.safe_load(Path(study_path).read_text())
    validation, test = study["validation_seeds"], study["test_seeds"]
    if not validation or not test or len(set(validation)) != len(validation) or len(set(test)) != len(test) or set(validation) & set(test):
        raise ValueError("Study validation and test seeds must be nonempty, unique and disjoint")
    output.mkdir(parents=True, exist_ok=True)
    (output / "model_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "study_config.yaml").write_text(yaml.safe_dump(study, sort_keys=False))
    choices = []
    for sleep, wake in study["threshold_candidates"]:
        results = []
        for scenario in study["validation_scenarios"]:
            cfg = scenario_config(config, study["scenarios"][scenario])
            for seed in validation:
                row, _ = evaluate_episode(cfg, seed, threshold_policy(sleep, wake), "threshold")
                row.update(scenario=scenario, sleep_threshold=sleep, wake_threshold=wake)
                results.append(row)
        choices.extend(results)
    _write_csv(output / "validation_metrics.csv", choices)
    ranked = []
    for sleep, wake in study["threshold_candidates"]:
        matching = [r for r in choices if r["sleep_threshold"] == sleep and r["wake_threshold"] == wake]
        ranked.append((score(matching), sleep, wake))
    _, sleep, wake = max(ranked)
    print(f"Validation-selected thresholds: sleep={sleep}, wake={wake}", flush=True)
    policies = {"always_on": always_on, "threshold": threshold_policy(sleep, wake)}
    rows, interval_rows = [], []
    for scenario, increase in study["scenarios"].items():
        cfg = scenario_config(config, increase)
        for seed in test:
            # Derive the surge window independently from the generated trace metadata.
            _, meta = generate_traffic(Network(cfg["network"]), cfg["traffic"], seed, return_metadata=True)
            for name, policy in policies.items():
                row, trace = evaluate_episode(cfg, seed, policy, name)
                start, end = meta["surge_start"], meta["surge_end"]
                in_window = trace[start:end] if start is not None else []
                offered = sum(x["offered"] for x in in_window)
                row.update(scenario=scenario, surge_start=start, surge_end=end, surge_region=meta["surge_region"], surge_satisfaction=sum(x["served"] for x in in_window) / offered if offered else None)
                rows.append(row)
                for t, item in enumerate(trace):
                    interval_rows.append({"scenario": scenario, "seed": seed, "policy": name, "step": t, "in_surge": start is not None and start <= t < end, **{k: v for k, v in item.items() if k not in ("region_offered", "region_served")}})
        print(f"Evaluated {scenario}: {len(test)} paired episodes", flush=True)
    references = {(r["scenario"], r["seed"]): r for r in rows if r["policy"] == "always_on"}
    for row in rows:
        ref = references[(row["scenario"], row["seed"])]
        row["energy_savings_percent"] = 100 * (1 - row["energy_kwh"] / ref["energy_kwh"])
        row["satisfaction_difference_pp"] = 100 * (row["satisfaction"] - ref["satisfaction"])
        row["surge_satisfaction_difference_pp"] = None if row["surge_satisfaction"] is None else 100 * (row["surge_satisfaction"] - ref["surge_satisfaction"])
    _write_csv(output / "episode_metrics.csv", rows)
    _write_csv(output / "interval_metrics.csv", interval_rows)
    rng = np.random.default_rng(study["bootstrap_seed"])
    summary = []
    metrics = ["energy_kwh", "energy_savings_percent", "satisfaction", "satisfaction_difference_pp", "coverage", "worst_region_satisfaction", "violation_fraction", "switches", "surge_satisfaction", "surge_satisfaction_difference_pp"]
    for scenario in study["scenarios"]:
        for name in policies:
            matching = [r for r in rows if r["scenario"] == scenario and r["policy"] == name]
            for metric in metrics:
                values = [r[metric] for r in matching if r[metric] is not None]
                if values:
                    lower, upper = _bounds(values, rng, study["bootstrap_samples"])
                    summary.append({"scenario": scenario, "policy": name, "metric": metric, "n": len(values), "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, "ci95_low": lower, "ci95_high": upper})
    _write_csv(output / "summary.csv", summary)
    plot_summary(summary, output)
    audit = audit_allocator(config, study, output)
    metadata = {"threshold_sleep": sleep, "threshold_wake": wake, "allocator_audit": audit, "uncertainty": "episode-level paired bootstrap percentile intervals; descriptive, synthetic traces", "test_seeds": test, "validation_seeds": validation}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Allocator audit: {audit}", flush=True)
    print(f"Results saved to {output}", flush=True)


def plot_summary(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(row["scenario"] for row in summary))
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for index, (metric, label) in enumerate((("energy_savings_percent", "Energy savings (%)"), ("satisfaction_difference_pp", "Demand served difference (percentage points)"))):
        selected = [next(r for r in summary if r["scenario"] == scenario and r["policy"] == "threshold" and r["metric"] == metric) for scenario in scenarios]
        means = np.array([r["mean"] for r in selected])
        low = np.array([r["ci95_low"] for r in selected])
        high = np.array([r["ci95_high"] for r in selected])
        axes[index].errorbar(x, means, yerr=[means - low, high - means], fmt="o", capsize=4)
        axes[index].axhline(0, color="gray", linewidth=0.8)
        axes[index].set_xticks(x, scenarios, rotation=20)
        axes[index].set_ylabel(label)
    fig.suptitle("Threshold vs always-on: paired episode means and 95% bootstrap intervals")
    fig.tight_layout()
    fig.savefig(output / "paired_comparison.png", dpi=150)
    plt.close(fig)
