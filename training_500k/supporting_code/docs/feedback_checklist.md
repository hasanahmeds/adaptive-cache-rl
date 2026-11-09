# Instructor feedback: implementation checklist

- Question: short-window features and temporally structured training after unseen shifts/scans.
- Contribution: representation/workload analysis and overhead, rather than DQN alone.
- Reward timing: one request per step; hit reward is measured before insertion.
- Actions: fixed cache slots; no sorting/reindexing of residents.
- Causality: histories update after the access; no future information or regime labels in observations.
- Core factorial: A basic/shuffled, B enhanced/shuffled, C basic/ordered, D enhanced/ordered.
- Matched training: same source traces and multisets within each seed across conditions.
- Matched evaluation: all policies see the same saved validation/test traces.
- Baselines: Random, LRU, LFU and windowed LFU; optional ARC deferred.
- Belady: future-aware mandatory-insertion bound, never a deployable competitor.
- Metrics: overall and post-event hit rate, miss curves, seeds, exploratory paired intervals.
- Costs: CPU processing time, approximate metadata, Q weights, training replay storage, modeled net benefit.
- Compute: CPU default; optional GPU inference timing kept separate.
- Reporting: preserve negative results; synthetic data and limited replication are explicit limitations.
- Outputs: PDF, CSVs, figures, source, tests, models, traces, settings, runtime and checksums.
- Final course requirements still need a student/rubric check; this checklist covers feedback supplied here.
