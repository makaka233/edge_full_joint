"""Read-only physical comparisons at fixed keys. Run only on trusted local artifacts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from edge_joint.native7200 import run_formal as sim
from edge_joint.native7200.training_records import settled_record
from edge_joint.native7200.validation.compare_resume import checked_manifest
from edge_d.native7200 import DirectMatrix39
from edge_s.native7200 import DuelingS24

BASE=sim.RESULTS/'NATIVE7200_FORMAL_20261212'
SHORT=sim.RESULTS/'NATIVE7200_FINAL_PERF_20261212/parallel'
OUT=sim.RESULTS/Path(__file__).parent.name
H=sim.H


def run_dir(seed):
    return BASE/str(seed)/'formal336_seed13_14'


def signature(rows):
    v=np.array([(x['arrival'],x['id'],x['user'],x['access'],x['service']) for x in rows],
               dtype='f8,i8,i8,i8,i8')
    return hashlib.sha256(v.tobytes()).hexdigest()


def inputs(demand,rng,p,cursor):
    rate=demand.node_demand(p*H,(p+1)*H).sum(0)[sim.STAGE_SERVICE]*sim.WORK
    rows=sim.create_rows(demand,rng,p,cursor)
    demand.advance()
    rate2=demand.node_demand((p+1)*H,(p+2)*H).sum(0)[sim.STAGE_SERVICE]*sim.WORK
    tail=[dict(arrival=q.time,id=cursor+len(rows)+i,user=q.user,access=q.access,service=q.service)
          for i,q in enumerate(demand.arrivals((p+1)*H,(p+1)*H+1.50001,rng))]
    return rate,rows,rate2,tail,signature(rows),signature(tail)


def score(r,p,x,old,data,action):
    rate,rows,rate2,tail,sig,tail_sig=data
    assert sim.legal(x)
    r.set_stage_work_rates(rate)
    r.arrivals(rows)
    for j in range(1,25):
        r.advance(p*H+300*j)
    assert r.verify()['code']==0
    r.set_stage_work_rates(rate2)
    r.arrivals(tail)
    r.advance((p+1)*H+1.50001)
    q=r.macro(p)
    assert q['pending']==0 and q['arrived']==len(rows)==q['completed']+q['timed_out']
    assert r.verify()['code']==0
    rec=settled_record(p,dict(action=action,layout=x,old=old),q)
    return dict(rec,sha=sig,tail_sha=tail_sig,layout_sha=hashlib.sha256(x.tobytes()).hexdigest(),
                fees=-rec['reward_raw']-.01*rec['e2e_penalized_ms'])


def snapshot(seed):
    file=run_dir(seed)/f'seed{seed}_evaluation.pt'
    expected=json.loads((BASE/'audit_local.json').read_text())['runs'][f'{seed}_336']['evaluation_sha256']
    assert sim.digest(file)==expected
    payload=torch.load(file,map_location='cpu',weights_only=False)
    cp=SHORT/str(seed)/f'seed{seed}_checkpoints/gs00008'
    assert checked_manifest(cp)['code_sha256']==sim.code_identity()
    state=torch.load(cp/'learner.pt',map_location='cpu',weights_only=False)
    with (run_dir(seed)/f'seed{seed}_engineering.csv').open() as f:
        formal=list(csv.DictReader(f))[:8]
    with (cp.parents[1]/f'seed{seed}_engineering.csv').open() as f:
        assert formal==list(csv.DictReader(f))
    with (run_dir(seed)/f'seed{seed}_raw.csv').open() as f:
        raw=list(csv.DictReader(f))
    assert all(float(raw[i]['reward_raw'])==q['reward_raw'] for i,q in enumerate(state['history']))
    assert state['s'].updates==8
    payload['eight_S']=state['s'].online.state_dict()
    return payload


def cross(seed,model,key):
    dem=sim.FormalDemand(sim.make_plan(key,'variable'),key)
    features=sim.placement_features(np.zeros((28,32),bool),dem)
    net=DirectMatrix39()
    layouts={}
    for label in ('early','late'):
        net.load_state_dict(model[label+'_D'])
        layouts[label]=sim.decode_scores_original(net(features).detach().numpy())
    layouts['actual']=np.asarray(model['late_layout'],dtype=bool)
    assert np.array_equal(layouts['actual'],np.load(run_dir(seed)/f'seed{seed}_final_layout.npy'))
    data=inputs(dem,np.random.default_rng(key+9202),0,0)
    for d,s,prior in [('early','early',False),('early','early',True),('early','eight',True),
                      ('early','late',True),('late','late',True),('actual','late',True)]:
        sched=DuelingS24()
        sched.load_state_dict(model[s+'_S'])
        x=layouts[d]
        r=sim.Runner('A')
        try:
            r.set_layout(x)
            r.set_native_s24(sched.eval(),epsilon=0.,seed=key+711,resource_q_prior=prior)
            rec=score(r,0,x,x,data,'BOOTSTRAP')
            yield dict(rec,seed=seed,key=key,d=d,s=s,prior=prior,
                       flips=int((x!=layouts['early']).sum()),min_nodes=int(x.sum(1).min()),
                       max_nodes=int(x.sum(1).max()))
        finally:
            r.close()


def branch(seed):
    cp=run_dir(seed)/f'seed{seed}_checkpoints/gs00328'
    state,r=sim.load_cp(cp,seed,336,'variable','source-thinning',300)
    p=state['next_period']
    old=state['layout']
    dem=state['demand']
    policy=state['d']
    try:
        new=policy.propose(sim.placement_features(old,dem),p)
        obs=sim.timing_observation(r,old,new,dem,state['previous'],state['anchor'],state['changed'],state['executed'])
        decision='REDEPLOY' if policy.decide(obs,p) else 'KEEP'
    finally:
        r.close()
    with (run_dir(seed)/f'seed{seed}_raw.csv').open() as f:
        raw=list(csv.DictReader(f))[p]
    assert raw['action']==decision
    rng=np.random.default_rng()
    rng.bit_generator.state=state['traffic_rng']
    data=inputs(dem,rng,p,state['cursor'])
    assert len(data[1])==int(raw['arrived'])
    for act,x in [('KEEP',old),('REDEPLOY',new)]:
        r=sim.Runner('A')
        try:
            r.restore_physical(cp/'physical.bin')
            assert r.time==p*H
            active=r.active()
            if not np.array_equal(old,x):
                r.set_layout(x)
            r.set_training_clock(state['s'].version,p)
            rec=score(r,p,x,old,data,act)
            if act==decision:
                assert int(raw['replicas'])==rec['replicas']
            yield dict(rec,seed=seed,chosen=decision,training_ms=float(raw['e2e_penalized_ms']),
                       flips=int((old!=new).sum()),active=active)
        finally:
            r.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT/'physical.jsonl')
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        def record(rows):
            for row in rows:
                print(json.dumps(row),file=f,flush=True)
                print(row['seed'],row.get('key'),row.get('d'),row.get('s'),row['action'],
                      row['e2e_penalized_ms'],row['timed_out'],flush=True)
        for seed in (13,14):
            model=snapshot(seed)
            for key in (911,912):
                record(cross(seed,model,key))
            record(branch(seed))


if __name__=='__main__':
    main()
