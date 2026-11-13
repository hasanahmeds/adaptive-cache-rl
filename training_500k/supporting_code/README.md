# Cache RL: 500,000-request training extension

Open Cache_RL_500k_One_Go.ipynb in a fresh Google Colab session. Choose a CPU runtime and Runtime > Run all. Authorize Google Drive once at the beginning. No old ZIP or data upload is needed. If Drive saving is disabled, download the results before ending the session.

Default profile: extended. Four conditions, three seeds each, 500,000 requests/model, 6 million requests total. The original profile remains progress (100,000/model). The smoke profile is a small software check, not a scientific result. Gamma stays 0.99; cache size stays 32; catalog stays 256. All source, tests and evaluation rules are retained.

The original epsilon schedule decayed from 1 to 0.05 over 30,000 requests. Extended training uses exploration_fraction=0.06, preserving that 30,000-request duration. It does not stretch exploration to 150,000 requests. No other learner hyperparameter is changed.

The notebook trains new models, evaluates them on identical validation/test traces, measures CPU overhead and approximate metadata, calculates paired exploratory intervals and miss-cost sensitivity, and runs the frozen-weight 16/32/64-slot probe. It generates five main figures, one capacity figure, eight additional figures, and a descriptive historical training-budget comparison figure. The old 100k reference is saved scores only, never old model weights. Historical/runtime differences are not isolated causal training effects. Negative changes remain in every output.

Each condition is trained for 125 complete episodes of 4,000 requests. Baselines have no offline training: Random, LRU, cumulative LFU and 256-request windowed LFU update on test requests. Belady uses future requests only as a bound. ARC remains deferred. Current test and probe namespaces were examined previously, so this extension is not an untouched confirmation study.

Results are saved under MyDrive/Cache_RL_500k/<RUN_NAME> when Drive storage is enabled. Keep RUN_NAME unchanged and deliberately set RESUME=True to skip checksum-verified completed models after a disconnect. An unfinished model restarts from its seed. Partial snapshots lack a complete replay-buffer/environment restoration path and are not treated as resumable training states. Settings and source fingerprints must still match.

The final results ZIP contains generated PDFs, all plots and CSVs, saved request streams, per-request hit arrays, trained models, initial signatures, runtime/package records, source, test results, source/config hashes and the independent audit. The analysis PDF uses this run's measurements. It is not the previously written 18-page final report, which needs updating after these results are reviewed.

Training took 23.59 minutes for 100k/model in the saved reference run. A fivefold linear extrapolation is about 118 minutes for training alone. Evaluation, analysis, export, Drive traffic and machine differences add time. This estimate is not a completion guarantee. A GPU comparison is not part of this notebook.

From an exported source folder:
    python -m pip install -r requirements.txt
    python fresh_pipeline.py --profile extended --out /path/to/new_run

Retain the 100k experiment and this extension separately. Longer training is not guaranteed to improve hit rates or offset overhead. Use validation for subsequent decisions and reserve untouched workloads for a future confirmatory study. Inspect the results and references before submitting a report.
