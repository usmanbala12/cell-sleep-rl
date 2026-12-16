# Experiment evidence

These are snapshots from completed local runs, included so the project findings can be inspected without executing the experiments. Generated rerun output is kept separately under the ignored `results/` directory. Metrics use simulated traffic and illustrative network and power parameters.

## Baseline study

The `baselines/` snapshot was produced with `uv run cellular-energy baselines` using the recorded `model_config.yaml` and `study_config.yaml`. Eight validation seeds were used to select threshold settings, followed by 16 paired test seeds for each of four scenarios. `summary.csv` contains means and episode-level bootstrap percentile intervals; `episode_metrics.csv` and `interval_metrics.csv` contain the underlying test measurements, and `validation_metrics.csv` records threshold-selection results. `metadata.json` includes seed lists and selected thresholds. `allocator_audit.csv` contains the independent maximum-flow comparison; `paired_comparison.png` visualizes the baseline results.

## DQN smoke experiment

The `smoke/` snapshot was produced with `uv run cellular-energy smoke` and the recorded `config.yaml`. It contains one 2,048-step training run and three paired test episodes. `run_metadata.json` records the seeds and training budget; `validation_history.csv`, `episode_metrics.csv`, and `interval_metrics.csv` provide measurements. The figures summarize the test results and one daily trace. The DQN checkpoint is not included; rerunning the smoke command generates a new checkpoint. Timing measurements depend on the machine.

These snapshots do not establish that DQN outperforms conventional baselines. The [research note](../report/README.md) describes the findings and limitations.
