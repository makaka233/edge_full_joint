"""Local contract check for accepted-layout ownership, factual timing and continuation."""
import argparse
import csv
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from research.D_LEARNED.policy import DirectMatrixPolicy
from research.FACTUAL_DST.placement_timing import FactualDT, Proposal


def learner():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        d = DirectMatrixPolicy(1, 2)
    return SimpleNamespace(d=d, dopt=torch.optim.Adam(d.parameters(), lr=.003),
                           cfg=SimpleNamespace(sigma=.5), d_updates=0)


def exercise():
    agent = learner()
    credit = FactualDT(agent, 123)
    credit.start_episode(24)
    base = torch.linspace(.01, 1., 78).reshape(1, 2, 39)
    original = np.array([[True, False]])
    alternative = np.array([[False, True]])
    x = torch.zeros(74)
    action_gaps_before = credit.online(torch.stack([x, x + .1])).detach().diff(dim=1)
    spans = []
    for p in range(1, 25):
        learned = p in (7, 15, 23)
        adopt = p in (1, 7, 19)
        matrix = (original if p < 7 or p >= 19 else alternative)
        candidate = matrix if adopt else ~matrix
        mean = agent.d.mean_from_features(base).detach()
        proposal = Proposal(base, mean + torch.tensor([.1, -.2]) if learned else None,
                            mean if learned else None, candidate)
        obs = x + .05 * p
        credit.record(p, None if p == 1 else obs, int(adopt), proposal, matrix)
        credit.settle(p, -3. + .1*p, x + .05*(p + 1), terminal=(p == 24))
        if p % 8 == 0:
            result = credit.update()
            spans.extend(result.get('d_spans', []))
            if p == 8:
                assert credit.option['first'] == 7
                assert not spans
                check = FactualDT(agent, 123)
                check.load_state_dict(deepcopy(credit.state_dict()))
                assert check.option['first'] == 7 and check.next_t == credit.next_t
                credit = check
    assert spans == [12] and credit.admitted_d == 1 and credit.credited_windows == 12
    assert credit.t_updates > 0 and credit.admitted_t == 23 and agent.d_updates == 1
    action_gaps_after = credit.online(torch.stack([x, x + .1])).detach().diff(dim=1)
    assert not torch.equal(action_gaps_after, action_gaps_before)
    assert credit.update()['t_new'] == credit.update()['d_new'] == 0
    n = credit.t_decisions
    credit.act(np.zeros(74), explore=False)
    assert credit.t_decisions == n
    try:
        credit.settle(24, -1., None, terminal=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate cohort settlement was accepted")
    print("One sampled adopted placement credited over exactly 12 windows across blocks; "
          "two rejected sampled proposals had no D credit; 23 eligible timing decisions "
          "entered factual multi-step TD and changed its action gap; persisted open option restored.")


def frozen_sensitivity(root, output):
    """Measure local Q-gap sensitivities at actual observations. No training updates."""
    from edge_joint import matched_service as native
    from edge_joint.joint_report import physical_evaluation
    from research.FACTUAL_DST.evaluate import CASES, SEEDS, checksum
    from research.FACTUAL_DST.train import restore_evaluation
    from scripts import exp115_parallel
    from scripts.exp115_train import make_case
    from scripts.prepare_joint_inputs import prepare

    prepare()
    torch.set_num_threads(1)
    native.install('multi')
    output.mkdir(parents=True, exist_ok=True)
    seed_case, index, _ = CASES['923']
    test_case = make_case(seed_case, 'test', index, h=168)
    spec = native.read('runs/results/EXP112/protocol.json')['candidate']
    with (root/'frozen'/f'cap10.5_{SEEDS[0]}_0_923'/'windows.csv').open() as f:
        expected = [r['external_sha256'] for r in csv.DictReader(f)][:16]
    runs = []
    with TemporaryDirectory(dir=output) as tmp:
        native.ROOT = Path(tmp)/'plans'
        for seed in SEEDS:
            weights=root/'candidate'/str(seed)/'snapshots'/'704.pt'
            learner=restore_evaluation(weights)
            observations=[]
            act=learner.t.act
            def observed(obs, epsilon):
                observations.append(obs)
                return act(obs,epsilon)
            learner.t.act=observed
            # The simulation owns its temporary plan directory, as in evaluate.py.
            with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
                result=physical_evaluation(learner,test_case,spec,periods=16)
            if result['external_step_hashes'] != expected or len(observations)!=15 or result['new_T_updates']:
                raise ValueError('Timing sensitivity probe did not use the registered frozen test prefix')
            x=torch.tensor(observations,dtype=torch.float32,requires_grad=True)
            q=learner.t.dt.online(x)
            gap=q[:,1]-q[:,0]
            jac=torch.autograd.grad(gap.sum(), x)[0]
            # Native compact indices: 11 = log1p(sim.active_requests);
            # the last dimension is the normalized remaining 168-window horizon.
            details=[dict(period=i+2, backlog_input=float(x[i,11].detach()),
                          horizon_input=float(x[i,-1].detach()), action_gap=float(gap[i].detach()),
                          dgap_d_backlog_input=float(jac[i,11]), dgap_d_horizon_input=float(jac[i,-1]))
                     for i in range(len(gap))]
            summary=dict(seed=seed, gs=704, case='923', weights_sha256=checksum(weights),
                         physical_windows=16, decisions=len(details), rows=details)
            for name in ('backlog','horizon'):
                values=[abs(r[f'dgap_d_{name}_input']) for r in details]
                summary[f'{name}_mean_abs_derivative']=float(np.mean(values))
                summary[f'{name}_nonzero']=sum(v>1e-9 for v in values)
            runs.append(summary)
    (output/'timing_sensitivity.json').write_text(json.dumps(runs, indent=2, allow_nan=False))
    for row in runs:
        print({k:v for k,v in row.items() if k!='rows'},flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,help='Root of completed frozen pilot for the optional 704-GS timing probe')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if bool(args.root) != bool(args.output):
        parser.error('Supply --root and --output together')
    exercise()
    if args.root:
        frozen_sensitivity(args.root,args.output)
