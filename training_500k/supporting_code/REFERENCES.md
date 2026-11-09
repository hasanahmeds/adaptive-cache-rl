# References and attribution

The project implements a custom simulator, synthetic workload generator, feature comparison,
shared per-object scoring policy and evaluation pipeline. It uses Stable-Baselines3's DQN learner,
Gymnasium interfaces, PyTorch neural-network operations, NumPy/Pandas and Matplotlib.
It is vanilla DQN, not Double DQN, a recurrent learner or a reimplementation of CACHEUS.

1. Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529-533.
   https://doi.org/10.1038/nature14236
2. Rodriguez et al. (2021). Learning Cache Replacement with CACHEUS. FAST '21, 341-354.
   https://www.usenix.org/conference/fast21/presentation/rodriguez
   Related work only. CACHEUS code/results are not used as a deployable baseline here.
3. Belady (1966). A study of replacement algorithms for a virtual-storage computer. IBM Systems Journal.
   https://doi.org/10.1147/sj.52.0078
   The implementation is a mandatory-insertion, future-aware bound, isolated from online observations.
4. Stable-Baselines3 2.6.0 DQN documentation.
   https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/dqn.html
5. Farama Foundation. Gymnasium: Create a Custom Environment.
   https://gymnasium.farama.org/introduction/create_custom_env/
6. PyTorch. Reproducibility notes.
   https://docs.pytorch.org/docs/stable/notes/randomness.html
   These notes describe reproducibility limits across releases/platforms and deterministic settings.
   They do not establish the cause of the historical difference in this experiment.

Use the course's required citation style in the final report. Check the course's policy on AI-assisted
code and writing, and disclose assistance where required. Do not claim sole unaided authorship.
