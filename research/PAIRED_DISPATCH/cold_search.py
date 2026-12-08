"""Registered constant-temperature, reward-only cold-start policy-search mechanism probe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.DST_ZERO_FRONTIER.attainable import make_layouts
from research.S_LEARNED.ranker import FEATURE_NAMES
from scripts import exp115_parallel
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare

PROTOCOL = Path(__file__).with_name('cold_search_protocol.json')
SEEDS = (20261113,20261117)
CASES = {923:20390511,924:20390512}
TAU = .5
SIGMA = .07
STEP = .15


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    temporary.replace(path)


def hash_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def initialise_worker(root):
    torch.set_num_threads(1)
    native.install('multi')
    native.ROOT=root/'private'


def initial_layout(root):
    initialise_worker(root/'layout')
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    case=make_case(20420521,'DS',0,h=8)
    with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
        env=native.world(case,spec)
    env.w.t=0
    matrix=make_layouts(env,caps=(10.5,),scenarios=12,temperature=.015)['cap10.5'][0]
    with (root/'layout.npy').open('wb') as f:
        np.save(f,matrix,allow_pickle=False)
    write(root/'layout.json',dict(case=case['id'],matrix=matrix_hex(matrix),file_sha256=hash_file(root/'layout.npy')))


def freeze_weights(learner,theta):
    s=learner.s
    if s.updates or s.groups_measured or s.cold_sampling!='resident-count':
        raise ValueError('Cold search requires original zero-GS outcome-ranker')
    with torch.no_grad():
        s.online.linear.weight.copy_(torch.as_tensor(theta,dtype=torch.float32)[None])
    s.online.cold_temperature=TAU
    s.online.freeze()
    assert not torch.any(s.online.output.weight).item()


def rollout(learner, case, matrix, theta, path, base_hash):
    freeze_weights(learner,theta)
    identity=dict(initial_weights_sha256=base_hash,seed=learner.seed,case=case['id'],theta=np.asarray(theta).tolist(),
                  matrix=matrix_hex(matrix),tau=TAU,protocol_sha256=hash_file(PROTOCOL))
    if path.exists():
        result=json.loads(path.read_text())
        if result['identity']!=identity:
            raise ValueError('Existing trajectory differs in protocol, source, layout, case, or weights')
        return result
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
        result=physical_evaluation(learner,case,spec,periods=case['slots'],policy='keep',
                                   placement_transform=lambda env,unused,p:matrix,allow_training_demand=True)
    if result['new_T_updates'] or not result['complete_episode']:
        raise ValueError('Incomplete fixed-layout rollout')
    rows=[]
    for index,(row,ext) in enumerate(zip(result['rows'],result['external_step_hashes'],strict=True)):
        if row['active_matrix']!=identity['matrix'] or index and row['action']!='KEEP':
            raise ValueError('Deployment changed within fixed-layout experiment')
        rows.append(dict(period=row['period'],reward_raw=row['reward_raw'],requests=row['requests'],
                         penalized_e2e_ms=1000*row['e2e_penalized'],holding=row['holding_cost'],
                         switch=row['switch_cost'],censored=row['censored'],drops=row['drops'],
                         trace_sha256=row['trace_sha256'],external_sha256=ext))
    m=result['metrics']
    record=dict(identity=identity,windows=rows,trace=result['trace_hash'],reward=m['reward'],
                penalized_mean_ms=m['task_penalized']*1000,p99_ms=m['p99']*1000,
                physical_fee=m['total'],severe=m['severe'],requests=m['requests'],
                censored=m['censored'],dropped=m['dropped'],terminal_backlog=m['terminal'])
    if not np.isclose(record['reward'],np.mean([r['reward_raw'] for r in rows]),rtol=1e-10,atol=1e-10):
        raise ValueError('Mean native physical reward disagrees with the settled windows')
    write(path,record)
    return record


def request_identity(record):
    return (record['trace'],tuple((r['trace_sha256'],r['external_sha256'],r['requests'])
                                 for r in record['windows']))


def source(args):
    root,base,seed=args[:3]
    initialise_worker(root/(f'worker_{seed}'))
    path=base/'candidate'/str(seed)/'snapshots'/'0.pt'
    learner,_=restored(path)
    assert learner.seed==seed and learner.steps==0 and not torch.any(learner.s.online.linear.weight).item()
    return learner,np.load(root/'layout.npy',allow_pickle=False),hash_file(path)


def train(args):
    root,base,seed=args
    learner,matrix,base_hash=source(args)
    theta=np.zeros(len(FEATURE_NAMES),dtype=np.float64)
    rng=np.random.default_rng(stable_seed('cold-search-directions-v1',seed))
    demand_seed=stable_seed('cold-search-demand-v1',seed)
    meta=root/'train'/str(seed)
    initial=learner.hashes()
    cp=lambda gs: root/'weights'/str(seed)/f'{gs}.json'
    write(cp(0),dict(seed=seed,gs=0,tau=TAU,theta=theta.tolist(),initial_weights_sha256=base_hash))
    for index in range(8):
        case=make_case(demand_seed,'DS',index,h=8)
        directory=meta/str(index)
        center=rollout(learner,case,matrix,theta,directory/'main.json',base_hash)
        fingerprint=request_identity(center)
        directions=rng.choice((-1.,1.),size=(2,len(theta)))
        estimates=[]
        diagnostics=[]
        for k,direction in enumerate(directions):
            positive=rollout(learner,case,matrix,theta+SIGMA*direction,directory/f'plus{k}.json',base_hash)
            negative=rollout(learner,case,matrix,theta-SIGMA*direction,directory/f'minus{k}.json',base_hash)
            if any(request_identity(r)!=fingerprint for r in (positive,negative)):
                raise ValueError('Antithetic trajectories did not serve identical physical requests')
            delta=positive['reward']-negative['reward']
            estimates.append(direction*delta/(2*SIGMA))
            diagnostics.append(dict(direction=direction.tolist(),positive_raw=positive['reward'],
                                    negative_raw=negative['reward'],difference=delta))
        grad=np.mean(estimates,axis=0)
        theta=theta+STEP*grad/max(1.,float(np.linalg.norm(grad)))
        gs=8*(index+1)
        record=dict(seed=seed,gs=gs,demand_seed=demand_seed,case=case['id'],main_reward=center['reward'],
                    main_requests=center['requests'],trace_sha256=center['trace'],directions=diagnostics,
                    gradient=grad.tolist(),gradient_norm=float(np.linalg.norm(grad)),theta_after=theta.tolist(),
                    source_sha256=base_hash)
        write(directory/'update.json',record)
        if gs in (32,64):
            write(cp(gs),dict(seed=seed,gs=gs,tau=TAU,theta=theta.tolist(),initial_weights_sha256=base_hash))
        print('cold_search training',seed,gs,round(center['reward'],5),flush=True)
    after=learner.hashes()
    assert all(v==after[k] for k,v in initial.items() if k!='S_online')
    return seed


def evaluate(args):
    root,base,seed=args
    learner,matrix,base_hash=source(args)
    report=[]
    for case_index,case_seed in CASES.items():
        case=make_case(case_seed,'test',case_index,h=168)
        fingerprint=None
        for gs in (0,32,64):
            state=json.loads((root/'weights'/str(seed)/f'{gs}.json').read_text())
            path=root/'frozen'/str(seed)/str(case_index)/f'{gs}.json'
            r=rollout(learner,case,matrix,state['theta'],path,base_hash)
            observed=request_identity(r)
            if fingerprint is None:
                fingerprint=observed
            elif observed!=fingerprint:
                raise ValueError('Original demand changed between cold checkpoints')
            record={k:r[k] for k in ('reward','penalized_mean_ms','p99_ms','physical_fee','requests','severe',
                                      'censored','dropped','terminal_backlog','trace')}
            report.append(dict(seed=seed,case=case_index,gs=gs,**record))
            print('cold_search frozen',seed,case_index,gs,round(r['reward'],5),flush=True)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--base',type=Path,required=True,help='Pilot output containing candidate/<seed>/snapshots/0.pt')
    ap.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=ap.parse_args()
    root,base=args.root.resolve(),args.base.resolve()
    root.mkdir(parents=True,exist_ok=True)
    prepare()
    stored=root/'protocol.json'
    if stored.exists() and stored.read_bytes()!=PROTOCOL.read_bytes():
        raise ValueError('Registered cold-search protocol changed')
    stored.write_bytes(PROTOCOL.read_bytes())
    initial_layout(root)
    tasks=[(root,base,s) for s in SEEDS]
    if args.workers==1:
        # Run in this process to avoid an idle Torch-loaded pool parent on small hosts.
        for task in tasks:
            train(task)
        results=[r for task in tasks for r in evaluate(task)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(train,tasks))
            results=[r for group in pool.map(evaluate,tasks) for r in group]
    for case_index in CASES:
        refs={request_identity(json.loads((root/'frozen'/str(s)/str(case_index)/f'{g}.json').read_text()))
              for s in SEEDS for g in (0,32,64)}
        assert len(refs)==1
    assert len(results)==12
    write(root/'summary.json',dict(protocol_sha256=hash_file(PROTOCOL),main_GS_per_seed=64,
                                   counterfactual_training_windows_per_seed=256,frozen_windows=2016,
                                   identities_verified=True,frozen=results))


if __name__=='__main__':
    main()
