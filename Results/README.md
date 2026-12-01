# Experimental results

**Source:** supplied `training_500k_20261129_180432_results.zip`, repackaged without altering its archived data under [`training_500k/`](../training_500k/). The curated files in this directory are byte-for-byte copies of the corresponding outputs in that archive.

## Setup and checks

| Property | Exported value |
| --- | --- |
| Learned conditions | A, B, C, D |
| Training seeds | 0, 1, 2 (12 models total) |
| Requests trained per model | 500,000 |
| Aggregate training requests | 6,000,000 |
| Cache size / catalog | 32 / 256 |
| Test traces | 5 per workload family |
| Saved software test outcome | 25 passed, 0 failures, 0 errors |
| Independent archived audit | Passed; 12 models verified |

## Test hit-rate summary

Values are mean hit rates from `training_500k/analysis/test/descriptive_summary.csv`. Each learned condition is averaged over the supplied seeds and traces; baseline means use their recorded traces. Higher is better.

| Workload | Best learned condition | Hit rate | LRU | Window LFU |
| --- | --- | ---: | ---: | ---: |
| Combined shift + scan | D | **60.54%** | 59.23% | 59.54% |
| Scan | A | **75.31%** | 64.83% | 75.94% |
| Popularity shift | C | **78.16%** | 74.52% | 76.96% |
| Stationary | A | **88.34%** | 76.25% | 88.49% |

Across four equally weighted workload-family means, learned A records **75.05%** and windowed LFU **75.23%**. The future-aware Belady policy averages **82.69%**, but is an offline bound.

The ordered enhanced condition D improves over LRU by **1.31 percentage points** on combined traces. Its result does not imply a universal advantage across workloads; on scans and stationary traces classical baselines can perform better.

The historical 100k-versus-500k comparison improves in 15 of 16 learned workload-condition pairs. This is **descriptive**, not a clean causal experiment: model training and execution environments differed, and test/probe traces had been inspected previously. See the recorded caveats in [`execution_summary.json`](../training_500k/execution_summary.json) and the reports.

## Highlights

![Evaluation hit rates](figures/test_hit_rates.png)

![Training curves](figures/learning_curves.png)

![Training-budget comparison](figures/budget_comparison.png)

![Capacity probe](figures/capacity_probe.png)

## Inspect the evidence

- [Raw per-trace test scores](tables/test_scores.csv), [family summaries](tables/hit_rate_summary.csv), [factorial comparisons](tables/factorial_effects.csv)
- [Historical 100k vs 500k comparison](tables/historical_budget_comparison.csv), [capacity-relative scores](tables/capacity_relative_to_lru.csv)
- [Misses after events](figures/post_event_misses.png), [seed variation](figures/seed_variability.png), [interval estimates](figures/factorial_intervals.png), [memory comparison](figures/metadata_memory.png)
- [Additional results PDF](../training_500k/additional_results/Additional_Results_and_Graphs.pdf) and [original run progress report](../training_500k/Progress_Report.pdf)
- [Independent audit](../training_500k/independent_audit/audit.json), [saved test report](../training_500k/verification.json), and [artifact manifest](../training_500k/artifact_manifest.json)

The plots and reports are snapshots of the supplied run, not newly rerun or newly verified ML experiments in this packaging step.
