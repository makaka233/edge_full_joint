"""V2. An isolated on-policy D update and frozen, paired holdout runs."""
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from edge_d.density_head import DensityHead
from edge_d.urban_graph import observe
from ..configuration import digest
from ..paths import CONFIG, PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_design import resources
from .environment_b_pair import S_FILE, S_SHA, require
from .urban_graph_audit import fingerprint, identity
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_profile import city_profile
from .urban_score_physics import _runtime
from .urban_value_physics import run_group
from .urban_value_step import assert_equal, fresh, replay_proposal, restore, snapshot, update


ROOT = RESULTS/'URBAN_D_VALUE_V2_20261213'
SEEDS = (15, 16)
TRAIN = ((14, 0, 20271301), (17, 3, 20271302), (20, 6, 20271303), (22, 9, 20271304))
TEST = ((34, 3, 20271401), (39, 6, 20271402))
DRAWS = tuple(range(810000, 810008))


def provenance(source):
    info = identity()
    del info['new_physical_gs'], info['optimizer_steps']
    here = Path(__file__).parent
    files = [PROJECT/'research'/ROOT.name/'PROTOCOL.md', *here.glob('urban_value*.py'),
             PROJECT/'edge_d/density_head.py', PROJECT/'edge_d/score_calibration.py']
    files += [here/(name+'.py') for name in (
        'prototype_city', 'urban_score_physics', 'urban_profile', 'urban_demand', 'prototype_demand',
        'city_profile', 'city_infrastructure', 'city_demand', 'city_value', 'environment_b_design',
        'environment_b_fork', 'environment_b_pair', 'prototype_verify', 'city_verify')]
    files += list(CONFIG.glob('*.json'))
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix():digest(p) for p in sorted(files)})
    return dict(**info, physics=source, seeds=SEEDS, train=TRAIN, test=TEST, train_draws=DRAWS,
                test_draws=[820000,820001], planned_gs=80, train_horizon=1, test_horizon=4,
                state='empty', sigma=.5, head='Q', lr=.0003, clip=5., optimizer='Adam')


def cold(hw):
    return observe(hw, counts=np.empty((0,32,10), dtype=np.int64),
                   utilization=np.empty((0,168)), old=None)


def proposal(learner, scores, head, draw):
    rng = torch.Generator().manual_seed(draw) if draw is not None else None
    return learner[2].propose(head, scores, 'B', generator=rng)


def metadata(learner, action, seed, version, mode, draw):
    x = action.solution.matrix
    return dict(seed=seed, version=version, mode=mode, draw=draw, model=fingerprint(learner[0]),
                offset=learner[2].offset, replicas=int(x.sum()),
                latent_sha256=sha256(action.latent.numpy()).hexdigest(),
                mean_sha256=sha256(action.mean.detach().numpy()).hexdigest(),
                log_density=None if draw is None else action.log_density.item(),
                objective=action.solution.objective, solver_seconds=action.solution.seconds)


def execute(run_one, case, n, actions, tags):
    rows = run_one(case, n, actions)
    require([row['arm'] for row in rows] == list(tags) and len({row['request_sha256'] for row in rows}) == 1,
            'Unpaired execution')
    for row in rows:
        name = row['arm']
        require(row['matrix_sha256'] == sha256(actions[name]).hexdigest()
                and row['demand'] == case[2] and row['gs'] == n, 'Action or request mixup')
        row.update(tags[name])
    return rows


def train(out, state, head, run_one, commit):
    learners = {s:fresh(s, state) for s in SEEDS}
    scores, samples = {}, {}
    for s, learner in learners.items():
        snapshot(out, s, 0, learner, commit, DRAWS)
        scores[s] = learner[0].scores(state).double()
        samples[s] = [proposal(learner, scores[s], head, k) for k in DRAWS]
    rows = []
    for i, case in enumerate(TRAIN):
        actions, tags = {}, {}
        for s in SEEDS:
            for j in (2*i, 2*i+1):
                name = f's{s}_d{j}'
                actions[name] = samples[s][j].solution.matrix
                tags[name] = metadata(learners[s], samples[s][j], s, 0, 'train', DRAWS[j])
        rows.extend(execute(run_one, case, 1, actions, tags))
    table(out/'train.csv', rows)
    frozen = {}
    for s, learner in learners.items():
        data = [r for r in rows if r['seed']==s]
        require(tuple(r['draw'] for r in data) == DRAWS and
                all(r['model']==fingerprint(learner[0]) for r in data), 'Off-policy samples')
        rewards = [r['reward'] for r in data]
        stats = update(learner, scores[s], samples[s], rewards)
        path = snapshot(out, s, 1, learner, commit, DRAWS)
        # A second, disposable computation from v0. Use native period ledgers, not cached rewards.
        replay = restore(out/f's{s}_v0.pt', state, commit, s, 0)
        new_scores = replay[0].scores(state).double()
        copied = [replay_proposal(new_scores, replay[2], k, a) for k,a in zip(DRAWS, samples[s])]
        ledger = [json.loads((out/str(r['demand'])/(r['arm']+'.jsonl')).read_bytes())['reward_raw']
                  for r in data]
        require(stats == update(replay, new_scores, copied, ledger), 'Update replay mismatch')
        frozen[s,0] = restore(out/f's{s}_v0.pt', state, commit, s, 0)
        frozen[s,1] = restore(path, state, commit, s, 1)
        for index in (0,1):
            assert_equal(frozen[s,1][index].state_dict(), replay[index].state_dict())
        with torch.no_grad():
            delta = frozen[s,1][0].scores(state) - scores[s]
        dump(out/f'update{s}.json', dict(**stats, seed=s, model_before=data[0]['model'], replay_exact=True,
             score_rms=delta.square().mean().sqrt().item(), max_score_shift=delta.abs().max().item(),
             checkpoint_sha256=digest(path), keys=DRAWS))
        print('RESTORED', s, stats, flush=True)
    return rows, frozen


@torch.no_grad()
def evaluate(out, state, head, run_one, frozen):
    prior = {k:fingerprint(v[0]) for k,v in frozen.items()}
    scores = {k:v[0].scores(state) for k,v in frozen.items()}
    means = {k:proposal(v, scores[k], head, None) for k,v in frozen.items()}
    rows, changes = [], []
    for i, case in enumerate(TEST):
        actions, tags = {}, {}
        for k,v in sorted(frozen.items()):
            s, version = k
            for mode, draw in (('mean',None), ('sample',820000+i)):
                name = f's{s}_v{version}_{mode}'
                a = means[k] if draw is None else proposal(v, scores[k], head, draw)
                actions[name] = a.solution.matrix
                tags[name] = metadata(v, a, s, version, mode, draw)
                tags[name]['mean_gap_bits'] = int((a.solution.matrix!=means[k].solution.matrix).sum())
        group = execute(run_one, case, 4, actions, tags)
        for s in SEEDS:
            for mode in ('mean', 'sample'):
                r,t = sorted((g for g in group if (g['seed'],g['mode'])==(s,mode)),
                             key=lambda g:g['version'])
                changes.append(compare(r,t,actions))
        rows.extend(group)
    require(prior == {k:fingerprint(v[0]) for k,v in frozen.items()}, 'Evaluation policy drift')
    table(out/'paired.csv', changes)
    return rows, changes


def compare(r, t, actions):
    require(r['request_sha256']==t['request_sha256'] and r['draw']==t['draw']
            and r['version']==0 and t['version']==1, 'Unpaired before/after')
    x,y = (actions[v['arm']] for v in (r,t))
    added, removed = (y & ~x).sum(1), (x & ~y).sum(1)
    fields = ('reward','completed_ms','penalized_ms','p99_completed_ms','timeouts','holding',
              'switch','replicas','cpu_peak_util','wired_peak_util','end_active')
    delta = {k:None if None in (t[k],r[k]) else t[k]-r[k] for k in fields}
    return dict(seed=r['seed'], demand=r['demand'], mode=r['mode'], draw=r['draw'],
                changed_bits=int((x!=y).sum()), same_stage_moves=int(np.minimum(added,removed).sum()),
                count_changes=int(np.abs(added-removed).sum()), **delta,
                passes=delta['reward']>0 and delta['penalized_ms']<0 and delta['timeouts']<=0)


def experiment(out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    city = city_profile()
    hw = city['hardware']
    receipt = json.loads(_sealed(STUDY/'receipt.json', RECEIPT_SHA))
    lib, weights, source = _runtime(receipt, city)
    info = provenance(source)
    dump(out/'identity.json', info)
    head, state = DensityHead(*resources(hw)), cold(hw)

    def run_one(case, n, actions):
        return run_group(out/str(case[2]), city, lib, weights, *case, n, actions)

    training, frozen = train(out, state, head, run_one, info['commit'])
    for r in training:
        r['mean_gap_bits'] = None
    test, pairs = evaluate(out, state, head, run_one, frozen)
    rows = training+test
    table(out/'summary.csv', rows)
    require(info==provenance(source) and digest(S_FILE)==S_SHA
            and sha256(weights).hexdigest()==source['scheduler']['s24']
            and digest(PROJECT/source['dll'])==source['dll_sha256'], 'Source or runtime drift')
    unique = {r['request_sha256']:r['arrived'] for r in rows}
    require(len(unique)==6 and len(training)==len(test)==16 and sum(r['gs'] for r in rows)==80,
            'Wrong physical budget')
    result = dict(commit=info['commit'], status='VERIFIED_ONE_UPDATE_PER_SEED',
                  train_gs=16, test_gs=64, updates={'D':2,'S':0,'T':0},
                  scored=sum(r['arrived'] for r in rows), distinct=sum(unique.values()),
                  mean_passes=sum(p['passes'] for p in pairs if p['mode']=='mean'),
                  max_work_error=max(r['max_work_error'] for r in rows),
                  max_capacity_error=max(r['max_capacity_error'] for r in rows),
                  seconds=time.perf_counter()-start)
    print('RESULT', result, flush=True)
    dump(out/'receipt.json', dict(**result, hashes={p.relative_to(out).as_posix():digest(p)
         for p in sorted(out.rglob('*')) if p.is_file()}))


def run(out):
    require(out.parent==ROOT.resolve(), 'Choose a fresh V2 folder')
    out.mkdir(parents=True, exist_ok=False)
    try:
        experiment(out)
    except Exception:
        dump(out/'failure.json', dict(trace=traceback.format_exc()))
        raise
