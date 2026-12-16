"""Training and reproducible smoke experiment command line."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import yaml
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from .env import CellularEnergyEnv
from .evaluate import evaluate_episode, score, tune_threshold
from .policies import always_on, threshold_policy


def load_config(path):
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    exp = config["experiment"]
    if set(exp["validation_seeds"]) & set(exp["test_seeds"]):
        raise ValueError("Validation and test seeds must be disjoint")
    if exp["training_seed"] in exp["validation_seeds"] + exp["test_seeds"]:
        raise ValueError("Training seed must be disjoint from evaluation seeds")
    return config


class ValidationCallback(BaseCallback):
    def __init__(self, config, output, interval):
        super().__init__()
        self.config, self.output, self.interval = config, output, interval
        self.best = None
        self.history = []

    def _on_step(self):
        if self.num_timesteps % self.interval:
            return True
        policy = lambda env, obs: self.model.predict(obs, deterministic=True)[0]
        results = [evaluate_episode(self.config, seed, policy, "dqn")[0] for seed in self.config["experiment"]["validation_seeds"]]
        current = score(results)
        self.history.append({"steps": self.num_timesteps, "energy_kwh": float(np.mean([r["energy_kwh"] for r in results])), "satisfaction": float(np.mean([r["satisfaction"] for r in results]))})
        if self.best is None or current > self.best:
            self.best = current
            self.model.save(self.output / "dqn_best")
        return True


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, output, steps):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    exp = config["experiment"]
    # Bound the training seed sequence so evaluation seeds can never be used.
    if exp["training_seed_start"] + steps // config["traffic"]["steps"] + 2 >= min(exp["validation_seeds"] + exp["test_seeds"]):
        raise ValueError("Training seed range overlaps evaluation seeds; move evaluation seeds higher")
    with open(output / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    sleep, wake = tune_threshold(config)
    print(f"Validation-selected thresholds: sleep={sleep}, wake={wake}", flush=True)
    env = CellularEnergyEnv(config, seed_start=exp["training_seed_start"])
    interval = min(exp["validation_interval"], steps)
    callback = ValidationCallback(config, output, interval)
    model = DQN("MlpPolicy", env, learning_rate=1e-4, buffer_size=100000, learning_starts=min(2000, max(32, steps // 4)), batch_size=64, gamma=0.99, train_freq=4, target_update_interval=1000, exploration_fraction=0.2, exploration_final_eps=0.05, policy_kwargs={"net_arch": [128, 128]}, device="cpu", seed=exp["training_seed"], verbose=0)
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=callback)
    training_seconds = time.perf_counter() - start
    if not (output / "dqn_best.zip").exists():
        raise RuntimeError("No validation checkpoint was produced")
    model = DQN.load(output / "dqn_best", device="cpu")
    policies = {"always_on": always_on, "threshold": threshold_policy(sleep, wake), "dqn": lambda env, obs: model.predict(obs, deterministic=True)[0]}
    results, traces = [], {}
    for name, policy in policies.items():
        for seed in exp["test_seeds"]:
            result, rows = evaluate_episode(config, seed, policy, name)
            results.append(result)
            traces[(name, seed)] = rows
            print(f"{name} seed={seed} energy={result['energy_kwh']:.3f} kWh satisfaction={result['satisfaction']:.3%}", flush=True)
    references = {r["seed"]: r["energy_kwh"] for r in results if r["policy"] == "always_on"}
    for row in results:
        row["energy_savings_percent"] = 100 * (1 - row["energy_kwh"] / references[row["seed"]])
    write_csv(output / "episode_metrics.csv", results)
    write_csv(output / "validation_history.csv", callback.history)
    trace_rows = []
    for (name, seed), rows in traces.items():
        for t, row in enumerate(rows):
            trace_rows.append({"policy": name, "seed": seed, "step": t, **{k: v for k, v in row.items() if k not in ("region_offered", "region_served")}})
    write_csv(output / "interval_metrics.csv", trace_rows)
    metadata = {"threshold_sleep": sleep, "threshold_wake": wake, "training_steps": steps, "training_seconds": training_seconds, "training_seed": exp["training_seed"], "training_trace_seed_start": exp["training_seed_start"], "validation_seeds": exp["validation_seeds"], "test_seeds": exp["test_seeds"], "model_parameters": int(sum(p.numel() for p in model.policy.parameters()))}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric, title in zip(axes, ["energy_kwh", "satisfaction", "switches"], ["Energy (kWh/day)", "Demand satisfaction", "Switches/day"]):
        vals = [[r[metric] for r in results if r["policy"] == name] for name in policies]
        ax.bar(list(policies), [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals], capsize=3)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    seed = exp["test_seeds"][0]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    for name in policies:
        rows = traces[(name, seed)]
        axes[0].plot(np.cumsum([r["energy_wh"] for r in rows]) / 1000, label=name)
        axes[1].plot([r["active"] for r in rows], label=name)
    axes[0].set_ylabel("Cumulative energy (kWh)")
    axes[1].set_ylabel("Active stations")
    axes[1].set_xlabel("10-minute interval")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "daily_trace.png", dpi=150)
    plt.close(fig)
    print(f"Results saved to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "baselines"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--study-config", default="configs/baseline-study.yaml")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    steps = args.steps if args.steps is not None else config["experiment"]["training_steps"]
    if steps < 1:
        parser.error("--steps must be positive")
    if args.command == "baselines":
        from .study import run_study
        run_study(config, args.study_config, args.output or Path("results/baselines"))
    else:
        run(config, args.output or Path("results/smoke"), steps)


if __name__ == "__main__":
    main()
