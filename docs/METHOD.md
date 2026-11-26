# Methods and reproducibility notes

The source implements a synthetic cache-replacement comparison with a 32-slot cache and 256-object catalog. Learned policies score candidate evictions using a DQN; conventional online reference policies include Random, LRU, LFU, and windowed LFU. A future-aware Belady policy is included as an **offline upper bound**, not as a deployable baseline.

Four training conditions (`A`, `B`, `C`, `D`) compare feature choices and whether training preserves request order. Workload generators include stationary popularity, popularity shifts, scans, and combined disturbances. The full workflow covers trace generation, training, paired evaluation, cost sensitivity, transfer to alternate cache capacities, and verification.

The original runnable source is preserved under [`training_500k/supporting_code/`](../training_500k/supporting_code/), with unit tests under `tests/`. All experiment files in `training_500k/` are provided as archived evidence. See the source [`README.md`](../training_500k/supporting_code/README.md) for detailed profile rules.

## Provenance

This Git history is a **synthetic reconstruction for packaging**, not recovered timestamps of the original work. Commit messages describe the files introduced into the *archive*, not verified dates of code development, model training, or report writing. The supplied final report is marked December 2, 2026, so its inclusion in a December 1 packaging commit must not be mistaken for an authentic earlier submission date.

The notebook `Cache_RL_500k_One_Go.ipynb` is mentioned by the original source README but **was not present in the provided ZIP**. The Python entry points and full exported run are included here.
