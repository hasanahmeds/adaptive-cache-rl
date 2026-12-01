# Adaptive Cache Replacement with Deep Reinforcement Learning

**CS898BG · 500,000-request experiment · Python / DQN / reproducible evaluation**

A research repository exploring whether deep reinforcement learning can choose cache evictions more effectively under changing demand. Four DQN training configurations are compared against Random, LRU, LFU, and windowed LFU on stationary, scan, shift, and combined request traces. Future-aware Belady serves only as an offline reference bound.

> **Archive provenance:** The project materials were supplied as a final-report ZIP containing a nested `training_500k_20261129_180432_results.zip`. This repository preserves the exported code and results. Its August–December 2026 Git commit dates are a **synthetically reconstructed packaging timeline**, not a recovered record of when the research was actually performed. [See the history disclosure](COMMIT_HISTORY.md).

## At a glance

| Measure | Value |
| --- | --- |
| Trained models | **12** (4 conditions × 3 seeds) |
| Training requests | **500,000 per model; 6 million total** |
| Cache capacity and catalog | **32** items and **256** possible objects |
| Top learned mean across workload families | **75.05%** (condition A) |
| Windowed LFU mean across families | **75.23%** |
| Enhanced ordered D on shift + scan | **60.54%** vs **59.23%** for LRU |
| Saved software validation | **25 tests passed**; independent run audit passed |

These are **observations from the supplied output**; they are not newly computed training runs. Neither the learned policy nor the longer training budget consistently dominates all baselines.

## Results

[![Hit rates by workload](Results/figures/test_hit_rates.png)](Results/README.md)

Read the full **[Results overview](Results/README.md)** for workload-level comparisons, figures, CSV tables, seed variation, transfer probes, budget analysis, and interpretation limits.

## Repository map

```text
.
├── README.md                        # Start here
├── Results/                       # Curated charts, summary tables, interpretation
├── training_500k/
│   ├── supporting_code/           # Original Python source and tests
│   │   ├── src/cache_study/       # Workloads, environment, DQN experiment, analysis
│   │   ├── tests/                 # Unit and audit-oriented checks
│   │   ├── run_project.py         # Train / test / review CLI
│   │   ├── fresh_pipeline.py      # Full training + analysis pipeline
│   │   └── requirements.txt
│   ├── evaluation/                # Held-out-labeled evaluation traces and scores
│   ├── models/                    # Exported trained DQN model artifacts
│   ├── traces/                    # Saved request streams and metadata
│   ├── analysis/                  # Primary plots and tables
│   ├── capacity_probe/            # Frozen-weight capacity transfer
│   ├── budget_comparison/         # Historical 100k vs 500k observations
│   ├── additional_results/        # Supplementary plots and results PDF
│   └── independent_audit/         # Exported verification evidence
├── docs/                          # Method notes and originally supplied reports
├── COMMIT_HISTORY.md              # Dated (synthetic) Git commit schedule
└── GITHUB_UPLOAD.md               # How to push *with Git history preserved*
```

## Run the source

Python 3.10+ and the dependencies in the source `requirements.txt` are expected; install a compatible PyTorch build for your system. Running the full extended experiment retrains all 12 models and can be resource-intensive. A `smoke` profile exists for short software checks.

```bash
cd training_500k/supporting_code
python -m pip install -r requirements.txt
python run_project.py --mode test --out ../../local_runs/test_checks
python fresh_pipeline.py --profile smoke --out ../../local_runs/smoke_run
# Full 500k-request profile: use a different output directory
python fresh_pipeline.py --profile extended --out ../../local_runs/new_extended_run
```

The supplied `supporting_code/README.md` refers to a Colab notebook named `Cache_RL_500k_One_Go.ipynb`; **that notebook was not included** in the uploaded archive. The Python modules, tests, generated results, and model files were provided and are preserved here.

## Key files

- [Final report (PDF)](docs/original_reports/CS898BG_Hasan_Project_Final_Report.pdf), [progress report (PDF)](docs/original_reports/CS898BG_Project_Progress_Report.pdf), and [presentation (PPTX)](docs/original_reports/CS898BG%20Cache%20RL%20Final%20Presentation%20%E2%80%94%20WSU%20Template.pptx).
- [Raw run configuration](training_500k/config.json), [execution summary](training_500k/execution_summary.json), [verification](training_500k/verification.json), and [audit](training_500k/independent_audit/audit.json)
- [Methodology and caveats](docs/METHOD.md), [source references](training_500k/supporting_code/REFERENCES.md), and [GitHub publishing guide](GITHUB_UPLOAD.md)

## Scientific limitations

Three seeds and synthetic workload families support exploratory, not broad production, conclusions. The historical training-budget comparison is descriptive; its differences are not fully attributable to training length. The test and capacity-probe namespaces had been inspected in prior work. Computational timings are not measured end-to-end production cache latency, and the Belady oracle uses unavailable future knowledge. See the [full Results discussion](Results/README.md).

## Attribution and sharing

The original course reports and code are supplied in their archived form. **No reuse license was included**; verify your rights before redistribution. The reports contain identifying academic details: review them before publishing a public repository. The Git author identity in the packaged synthetic history is a neutral placeholder; see [how to configure your own verified GitHub identity](GITHUB_UPLOAD.md). Do not present synthetic dates as verified activity history.
