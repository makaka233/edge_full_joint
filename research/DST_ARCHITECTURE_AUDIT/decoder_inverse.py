"""Test imitation and causal budgeted search through the unchanged native D decoder."""
import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix, service_tables
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import AUDIT_CASES
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


def search(learner,env,case):
    with torch.no_grad():
        source=learner.d(env).cpu().numpy().astype(float)
    cfg=replace(learner.cfg,freeze_ds=True)
    def decode(z):
        return physics.decode_placement(cfg,env,z,case['decoder']).matrix
    original=decode(source)
    target,geo=optimize_matrix(env,original)
    demand=env.w.node_demand()
    weights=demand/demand.sum()
    steps=(env.w.stages[:,1,None,None]*env.w.path_seconds_per_mbit[None,:,:]
           +env.w.stages[:,0,None,None]/env.w.nodes[None,None,:,0])
    def proxy(m):
        return float(sum(weights[:,s] @ service_tables(chain,m,steps)[1]
                         for s,chain in enumerate(env.c.services)))
    ovalue,tvalue=proxy(original),proxy(target)
    if not np.allclose([geo['proxy_initial_seconds'],geo['proxy_final_seconds']],[ovalue,tvalue]):
        raise ValueError('The optimization and selection objectives differ')
    budget=footprint(env,original)
    seen={}
    groups={'near':(int(np.count_nonzero(original^target)),ovalue),
            'budget':(ovalue,0)}
    heads={'near':source.copy(),'budget':source.copy()}
    best={'near':original,'budget':original}
    evaluated=0
    cap_legal=0
    exact_counts=0
    def visit(z):
        nonlocal evaluated,cap_legal,exact_counts
        mat=decode(z);evaluated+=1
        key=matrix_hex(mat)
        if key in seen:return
        predicted=proxy(mat)
        distance=int((mat^target).sum())
        price=footprint(env,mat)
        same_counts=np.array_equal(mat.sum(1),original.sum(1))
        seen[key]=(distance,predicted,price,same_counts)
        if same_counts:exact_counts+=1
        nr=(distance,predicted)
        if nr<groups['near']:
            groups['near']=nr;heads['near']=z.copy();best['near']=mat
        if price<=budget+1e-10:
            cap_legal+=1
            br=(predicted,distance)
            if br<groups['budget']:
                groups['budget']=br;heads['budget']=z.copy();best['budget']=mat
    visit(source)
    # Search controls directly; the actor network need not be able to output them.
    # Alternate coordinate descent for two objectives with seeded sparse/global proposals.
    rng=np.random.default_rng(781610+learner.seed)
    for goal,step in [('near',1.5),('budget',1.5),('near',.5),('budget',.5)]:
        for index in rng.permutation(len(source)):
            center=heads[goal].copy()
            for sign in (-1.,1.):
                proposal=center.copy();proposal[index]+=sign*step;visit(proposal)
    for i in range(160):
        center=(heads['near'] if i%2 else heads['budget']).copy()
        idx=rng.choice(len(source),size=(3,12,len(source))[i%3],replace=False)
        center[idx]+=rng.normal(size=len(idx))*(.35,1.5,4.,10.)[i%4]
        visit(center)
    mats=dict(native=original,direct=target,nearest=best['near'],budget_best=best['budget'])
    report=dict(calls=evaluated,unique_layouts=len(seen),within_price=cap_legal,exact_stage_counts=exact_counts,
        exact_native_positive_control=bool(np.array_equal(decode(source),original)),
        native_dim=len(source),control_range='finite numerical search; global controls are not bounded by this experiment',
        direct_swaps=len(geo['moves']),matrices={
            key:dict(matrix=matrix_hex(mat),bits_from_direct=int((mat^target).sum()),
                     bits_from_native=int((mat^original).sum()),replicas=int(mat.sum()),footprint=footprint(env,mat),
                     predicted_solo_ms=1000*proxy(mat),per_stage_counts=mat.sum(1).tolist())
            for key,mat in mats.items()})
    return mats,report


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    args.output.mkdir(parents=True,exist_ok=False)
    native.ROOT=args.output/'private'
    exp115_parallel.plan_guard=lambda seed:nullcontext()
    native.install('multi')
    checkpoint=args.checkpoint
    model,identity=load_policy(dict(kind='checkpoint',path=str(checkpoint),sha256=file_hash(checkpoint)))
    release_training_replay(model,identity)
    case=exp115_train.make_case(AUDIT_CASES[args.case][0],'test',AUDIT_CASES[args.case][1],h=168)
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    env=native.world(case,candidate)
    mats,summary=search(model,env,case)
    # The positive control must decode to the factual native command at t=0.
    with (args.reference/'periods.jsonl').open(encoding='utf-8') as f:
        initial=json.loads(f.readline())['candidate_matrix']
    if initial!=matrix_hex(mats['native']):
        raise ValueError('Native decoder did not reproduce the archived first command')
    save(args.output/'search.json',dict(seed=model.seed,case=args.case,training_gs=identity['training_gs'],**summary))
    if not args.physical:return
    flows=json.loads((args.reference/'flows.json').read_bytes())['external_step_hashes']
    for name in ('native','direct','nearest','budget_best'):
        mat=mats[name]
        with patch.object(physics,'decode_placement',return_value=SimpleNamespace(matrix=mat)):
            episode=physical_evaluation(model,case,candidate,policy='keep')
        if episode['external_step_hashes']!=flows or any(r['active_matrix']!=matrix_hex(mat) for r in episode['rows']):
            raise ValueError('Physical comparison did not preserve arrivals and layout')
        save(args.output/(name+'.json'),dict(metrics=episode['metrics'],matched_periods=len(flows),
              periods=[{k:r[k] for k in ('period','requests','reward_raw','e2e_penalized','p99','holding_cost','switch_cost')}
                       for r in episode['rows']]))
        del episode


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--case',choices=AUDIT_CASES,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--physical',action='store_true')
    run(p.parse_args())
