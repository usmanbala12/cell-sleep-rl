# Traffic-Aware Base Station Sleep Scheduling for Energy-Efficient Cellular Networks: A Reinforcement Learning Study

A CPU-friendly research prototype exploring how cellular base stations can reduce energy use during changing traffic demand while maintaining network service. It combines a seven-station simulator, conventional scheduling baselines, and a deep Q-network (DQN) in a reproducible synthetic evaluation.

**Research question:** Can adaptive sleep scheduling save energy while maintaining service, and does reinforcement learning justify its complexity compared with a tuned threshold policy?

## Current findings

In a synthetic baseline study, a validation-tuned threshold policy saved **20.3–20.4% energy** relative to an always-on network across four traffic scenarios. On the strongest regional surge, it served **99.667% of demand during the surge window**, compared with 100% for always-on. Results are means across 16 paired test episodes per scenario; a regional surge increases traffic in one simulated region for one hour.

![Paired threshold-policy energy savings and service difference, with bootstrap intervals across synthetic test episodes](evidence/baselines/paired_comparison.png)

The expanded study compares the threshold and always-on baselines. A separate, preliminary DQN smoke experiment uses one 2,048-step training run and three test episodes; it is a pipeline check, not a reliable comparison of RL performance. Results come from a simplified simulator and are not claims about a real cellular network.

Explore the [research note](report/README.md), [baseline results](evidence/baselines/summary.csv), [per-episode metrics](evidence/baselines/episode_metrics.csv), and [experiment configurations](evidence/baselines/study_config.yaml). The [evidence guide](evidence/README.md) explains the included artifacts and their provenance.

## Approach

- **Network:** seven overlapping base stations cover a 20 × 20 demand grid across a 2 km × 2 km area. Synthetic business and residential patterns, noise, and localized surges provide time-varying traffic.
- **Policies:** always-on, a hysteresis-based threshold policy, and DQN use the same allocator, station-state transitions, safety checks, and one-action-per-interval limit.
- **Constraints:** stations have finite capacity, coverage, minimum active and sleep dwell times, and a configurable wake delay. A guard rejects sleep requests that fail coverage or current-demand capacity checks; later demand surges can still cause unmet traffic.
- **Evaluation:** report energy, demand satisfaction, coverage, worst-region satisfaction, switches, and surge-window service. Baseline thresholds and DQN checkpoints are selected on validation episodes before held-out testing.

The greedy allocator serves geographically constrained demand first and respects coverage and capacity. An independent maximum-flow audit found no measurable service gap in 300 sampled traffic/configuration snapshots; this sample does not establish general optimality.

## Run locally

Requirements: Python **3.12 or later**, [uv](https://docs.astral.sh/uv/), and a CPU. The lockfile records the dependency versions; the configured PyTorch wheel source is CPU-only.

```bash
uv sync --locked --extra dev
uv run --locked pytest -q
uv run --locked cellular-energy smoke
uv run --locked cellular-energy baselines
```

The smoke command trains one short DQN and evaluates it against the baselines. The baseline command tunes the threshold on eight validation seeds and tests it on 16 disjoint seeds across normal traffic and three surge levels. Generated files go to `results/smoke/` and `results/baselines/`; rerunning a command overwrites files in its output directory. Use `--output` to choose another directory. Change model settings in [`configs/default.yaml`](configs/default.yaml) and baseline scenarios in [`configs/baseline-study.yaml`](configs/baseline-study.yaml); pass `--config` or `--study-config` to select alternatives.

For the smoke run, `--steps` changes the DQN training budget. CPU training time depends on the machine and chosen budget. A credible RL comparison needs multiple independent training runs, more held-out episodes, service-matched comparisons, and uncertainty estimates.

## Model assumptions and limitations

The simulator makes deliberate simplifying assumptions: circular distance-based coverage; fixed 100 Mbps station capacity; aggregate, observable offered demand; and no interference, individual users, mobility, handover overhead, or detailed radio propagation. A waking station cannot serve traffic for the configured number of complete 10-minute intervals. The current experiments use synthetic traffic, not real network traces.

The power model is illustrative: active power is 130 W plus up to 100 W with load, sleep power is 50 W, and waking power is 150 W. The model adds 2 Wh per accepted transition. These numbers and the 99% demand-satisfaction target are experimental assumptions, not calibrated commercial specifications or an industry-standard guarantee.

The baseline study measures paired differences on held-out synthetic episodes and reports episode-level bootstrap percentile intervals. The strongest surge represents a 200% increase in one region. See the [research note](report/README.md) for sample sizes, results, uncertainty, and caveats.

## Project layout

| Path | Contents |
| --- | --- |
| [`src/cellular_energy/`](src/cellular_energy/) | Simulator, policies, environment, evaluation, and experiment commands |
| [`configs/`](configs/) | Network, training, and baseline-study settings |
| [`tests/`](tests/) | Simulator, allocation, reproducibility, and study checks |
| [`evidence/`](evidence/) | Curated measurements, figures, and configurations from completed runs |
| [`report/`](report/) | Research note and interpretation |

## References

The power model is a simplified utilization-based approximation inspired by Auer et al., [How Much Energy Is Needed to Run a Wireless Network?](https://doi.org/10.1109/MWC.2011.6056691). For related work combining traffic prediction and RL, see [Deep Reinforcement Learning with Spatio-temporal Traffic Forecasting for Data-Driven Base Station Sleep Control](https://arxiv.org/abs/2101.08391). This project is an independent empirical investigation of an established research direction.
