# P32 deployment location learning study

**Status: diagnostic only, not accepted as trained deployment optimizer.** Position matters even when all stage replica counts are held fixed; learning pilots are too short to prove convergence or optimality.

Base P30 fixed commit `2cd3d839dbb5a7d94055baac9603cc9f937fc282`; P31 branch head `ac6268f83f01b75888975f58da5b0c426ed3f411`. This P32 branch retains old materials. Under `research/P32`, code and raw evidence are research-only and do not replace the original P30 learner.

Read `P32_RESEARCH.md` for the full study, results, limitations and reproduction commands. Local full research ZIP includes `P30_仿真环境与联合短训工程.zip` (historic checkpoints); source-only GitHub branch does **not** contain historical weights. Restore the user's local original P30 archive to reproduce evaluations against mature frozen S336. Keep training H982/H983 separate from evaluation H994-H997; H986/H987 are diagnostic location comparisons. Holdout results already examined are exploratory, not untouched confirmatory tests for future algorithms.

All layout comparisons maintain original coverage and RAM/SSD feasibility. Count-preserving swaps are used *only* to isolate position effects; the deployed D decoder remains a one-shot unrestricted legal 28x32 matrix. Training-only positive-position targets are **not** accepted as the final deep-RL algorithm.