# Research note: synthetic cellular sleep scheduling

## Question and method

Can an adaptive base-station sleep controller save energy while retaining service? This prototype evaluates a DQN against an always-on reference and a threshold policy tuned on separate validation episodes. A seven-station, coverage- and capacity-constrained synthetic simulator models active, sleeping, and waking states. All policies use the same action rate, allocator, transition constraints, and safety guard.

## Experimental setup

The default smoke run uses one short DQN training run, three validation traces, and three paired held-out synthetic test traces. The recorded settings and outputs are included in [`evidence/smoke/`](../evidence/smoke/); running `uv run cellular-energy smoke` produces a new run in `results/smoke/`. Energy is expressed in kWh per simulated day; service is the fraction of offered demand served. The validation target of 99% is a research target rather than a network standard. Results should be compared against always-on feasibility, particularly during demand surges.

## Results and interpretation

The default 2,048-step smoke run produced the following means over three paired test episodes. Savings are averaged from paired comparisons with always-on; satisfaction is averaged across episodes.

| Policy | Energy (kWh/day) | Energy savings | Demand served | Switches/day |
| --- | ---: | ---: | ---: | ---: |
| Always-on | 27.670 | 0.00% | 100.000% | 0.00 |
| Threshold | 22.085 | 20.20% | 99.965% | 3.67 |
| DQN | 24.243 | 12.39% | 100.000% | 2.00 |

These are measurements from one smoke run, not evidence that either learned or heuristic behavior will generalize. The threshold policy used less energy in this small sample, while the DQN maintained slightly higher mean service. Consult the [smoke evidence](../evidence/smoke/) for episode metrics, validation history, figures, and run metadata. A credible comparison needs multiple independent training seeds, more held-out traces, and uncertainty estimates, with energy compared at comparable service levels.

## Limitations

Traffic and power parameters are illustrative, circular coverage omits propagation and interference, allocation is greedy, and waking delays are discretized into full 10-minute intervals. No real-world network or physical hardware is represented. Forecast-aware controls, trace-driven experiments, and sensitivity analysis remain future work.

## Expanded baseline study

A subsequent synthetic baseline study tuned the threshold on eight validation seeds using normal and 100% surge conditions, then tested 16 distinct paired seeds for each of four scenarios. Each surge affects one region for one simulated hour; the same seeds use the same background demand and surge timing across scenarios. The table reports per-episode means. Savings are paired against always-on on the same scenario and seed. Surge satisfaction is calculated only over the surge window and all grid cells; it is not a region-specific result.

| Scenario | Threshold energy saving | Threshold daily demand served | Threshold demand served during surge | Always-on daily demand served |
| --- | ---: | ---: | ---: | ---: |
| Normal | 20.44% | 99.996% | — | 100.000% |
| 25% regional surge | 20.43% | 99.996% | 100.000% | 100.000% |
| 100% regional surge | 20.38% | 99.995% | 99.976% | 100.000% |
| 200% regional surge | 20.29% | 99.972% | 99.667% | 100.000% |

For the 200% surge, the paired difference in surge-window demand satisfaction relative to always-on averaged −0.333 percentage points; its episode-level percentile bootstrap 95% interval was approximately −0.702 to −0.049 percentage points. This is descriptive evidence for these synthetic episodes, not a claim about field performance. Daily averaging obscures the larger short-lived service deficit during the surge. All-on served all offered demand in these particular test episodes; it is not necessarily feasible under greater demand.

An independent maximum-flow audit of 300 seeded traffic/configuration snapshots found no greedy allocation service gap above 10⁻⁷ Mbps. The sample includes arbitrary active masks and is not exhaustive: it cannot prove greedy allocation is optimal generally or validate the topology and traffic assumptions. The [baseline evidence](../evidence/baselines/) includes paired metrics, uncertainty intervals, audit samples, and configurations; reproduce the study with `uv run cellular-energy baselines`. This study does not evaluate DQN or establish whether RL outperforms the threshold policy.
