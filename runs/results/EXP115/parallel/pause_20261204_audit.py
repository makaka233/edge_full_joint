"""Read-only learning-state verification after the user-requested EXP115 pause."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
from edge_joint import matched_service as e
from scripts.exp115_train import verify


def main():
    torch.set_num_threads(1)
    root = Path('runs/results/EXP115')
    plan = e.read(root / 'protocol.json')
    verify(plan)
    receipt = e.read(root / 'completion_receipt.json')
    assert receipt['status'] == 'paused' and not receipt['failures']
    assert receipt['at'] >= '2026-12-04T10:21:00+08:00'
    budget_before = e.read(root / 'physical_budget.json')
    assert budget_before['attempted'] == budget_before['completed']
    assert budget_before['tail_attempted'] == budget_before['tail_completed']
    workers = []
    for arm in plan['arms']:
        for seed in plan['seeds']:
            folder = root / arm / f'seed{seed}'
            complete = (folder / 'completion.json').exists()
            if not complete:
                assert e.read(folder / 'stopped.json')['status'] == 'paused'
            budget = e.read(folder / 'physical_budget.json')
            assert budget['attempted'] == budget['completed']
            transaction = e.read(folder / 'transaction.json')
            if not transaction['committed']:
                assert transaction['budget_at_start'] == budget, 'Uncommitted physical work'
            e.install(arm, seed)
            engine = e.Engine(folder, plan)
            models = {}
            for name in ('last', 'best'):
                path = folder / f'models/{name}.pt'
                before = e.sha(path)
                learners, meta = engine.load(name)
                assert e.sha(path) == before
                models[name] = dict(
                    path=str(path), sha256=before,
                    complete_learning_state_roundtrip=True,
                    counts=learners.counts(), model_hashes=learners.hashes(),
                    state_digest=e.digest(learners.state()),
                    training_gs=meta.get('training_gs'),
                    optimizer_state_entries=dict(D=len(learners.dopt.state),
                        baseline=len(learners.gopt.state), S=len(learners.s.optimizer.state),
                        **({'T': len(learners.t.optimizer.state)} if hasattr(learners, 't') else {})))
                if name == 'last':
                    done = set(meta['done'])
                    if transaction['committed']:
                        assert transaction['job'] in done
                    assert all(learners.counts()[k] == budget[k] for k in ('D', 'baseline', 'S'))
                    assert not hasattr(learners, 't') or learners.t.updates == budget['T']
                    missing = [job for job in done if job != 'scales' and not (folder / f'compact/{job}.json').exists()]
                    assert not missing, missing
                del learners, meta
            workers.append(dict(arm=arm, seed=seed, complete=complete,
                budget=budget, transaction=transaction, models=models))
    assert e.read(root / 'physical_budget.json') == budget_before
    result = dict(passed=True, at=e.now().isoformat(), new_physical_gs=0,
        new_gradients=0, source_identity_verified=True, budget=budget_before,
        receipt=receipt, workers=workers,
        resume_command=r'C:\tool\python\python.exe scripts/exp115_train.py --phase resume --arm both')
    target = root / 'parallel/pause_20261204_audit.json'
    e.write(target, result)
    print(json.dumps(dict(passed=True, evidence=str(target),
        workers=[dict(arm=w['arm'], seed=w['seed'], complete=w['complete'],
            training_gs=w['models']['last']['training_gs'], counts=w['models']['last']['counts']) for w in workers]), ensure_ascii=False))


if __name__ == '__main__':
    main()
