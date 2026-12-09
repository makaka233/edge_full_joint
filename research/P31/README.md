# P31 — deployment credit and paired physical learning diagnostic

**Status: NOT ACCEPTED as a successful RL improvement.** Two model seeds have opposing held-out outcomes, unequal training budgets, and only 4 physical windows per evaluation. This research branch is a reproducible stage-A diagnosis, not a joint-training milestone.

## Restore original P30, unchanged

This branch descends from commit `2cd3d839dbb5a7d94055baac9603cc9f937fc282` and preserves its original `research/P30/P30_source_no_models.tar.xz`. That archive contains P30 source only, **not** the historic checkpoints; the P31 paired experiments require the owner's complete P30 research archive, `P30_仿真环境与联合短训工程.zip`. The separate local P31 ZIP includes that original archive unchanged for independent replays. Do not silently substitute random or arbitrary weights for the historic mature-S baseline.

```bash
unzip P30_仿真环境与联合短训工程.zip -d p30_work
cd p30_work
bash run.sh prepare
bash run.sh check
bash run.sh smoke
mkdir -p phase31
cp ../paired_d.py ../credit_contract.py ../replay_credit.py phase31/
touch phase31/__init__.py
export PY="$(command -v python)"
export ENGINE="$PWD/runtime/engine"
bash phase28/local.sh -m phase31.credit_contract
bash phase28/local.sh -m phase31.paired_d --seed 20261113 --steps 2 --windows 4 --out /tmp/p31-13
bash phase28/local.sh -m phase31.paired_d --seed 20261117 --steps 1 --windows 8 --out /tmp/p31-17
```

Run each output in a **fresh** directory. These experiments are computationally expensive and, when uninterrupted, run more evaluation than the short prefixes documented here. Training cases H982/H983 only; H986/H987 never used for training or checkpoint selection. Historic S336 is fixed and reused for each seed. Only the randomly initialized D actor's 896 cell biases are updated in the pilot. T is not trained in this isolation experiment, and the physical time base, KKT, original reward, feasibility, and all service parameters remain unchanged.

`credit_contract.py`: deterministic test of original D trace receiving unexecuted proposal scores.
`paired_d.py`: training-only physical antithetic score-gradient pilot; native physical Reward is the only objective, and **inference uses one D matrix**.
`replay_credit.py`: exactly reproduces completed gradient updates from saved real physical Reward pairs; never invents missing returns.
`results/holdout_summary.csv`: all four frozen 4-window outcomes.
`results/raw_evidence.jsonl`: all completed true native per-window before/after and training-pair records (one row per file).
`results/attempted_runs.log`: logs of completed prefixes and interrupted runs; do not conceal timeouts.
`P31_RESEARCH.md`: full Chinese methodology, findings and limitations.

Recreate raw plots from `raw_evidence.jsonl`, never smooth/truncate/drop failed records. GitHub backups intentionally omit model weights; original public source plus owner's local complete P30 zip are needed for physically comparable reruns.
