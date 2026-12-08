"""Attribute frozen 0/32 and 32/704 changes to D and S at an exactly fixed native T."""
import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST.evaluate import CASES, checksum, encode_hashes, WINDOW_COLUMNS
from scripts import exp115_parallel
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare

SEEDS=(20261113,20261117)
STREAMS=('923','924')
KEYS=('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal')


def get(path):
    return json.loads(path.read_bytes())


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=path.with_suffix('.tmp')
    stage.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    stage.replace(path)


def csv_out(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)


def snapshot(root,seed,gs):
    return root/'native'/'snapshots'/str(seed)/f'{gs}.pt'


def early_T(root,seed):
    models=[restored(snapshot(root,seed,g))[0] for g in (0,32)]
    a,b=(x.t for x in models)
    assert a.updates==b.updates==a.decisions==b.decisions==0
    assert type(a.online)==type(b.online) and a.act.__func__ is b.act.__func__
    states=[t.state() for t in (a,b)]
    diffs=[k for k in states[0] if native.digest(states[0][k])!=native.digest(states[1][k])]
    assert set(diffs)<={'meta'} and states[0]['input_contract']==states[1]['input_contract']
    head=[native.digest(t.online.state_dict()) for t in (a,b)]
    assert head[0]==head[1]
    meta_diff=sorted(k for k in set(states[0]['meta'])|set(states[1]['meta']) if
                     native.digest(states[0]['meta'].get(k))!=native.digest(states[1]['meta'].get(k)))
    return dict(seed=seed,network=type(a.online).__module__+'.'+type(a.online).__name__,
                greedy_action_implementation=a.act.__func__.__module__+'.'+a.act.__func__.__qualname__,
                greedy_epsilon=0,network_tensor_sha256=head[0],input=states[0]['input_contract'],
                changed_top_level_state=diffs,changed_training_meta=meta_diff,
                weights=[checksum(snapshot(root,seed,g)) for g in (0,32)])


def original(root,seed,case,gs):
    directory=root/'frozen'/f'native_{seed}_{gs}_{case}'
    r=get(directory/'summary.json')
    assert (r['seed'],r['gs'],r['case'],r['periods'])==(seed,gs,case,168)
    assert r['weights']==checksum(snapshot(root,seed,gs)) and r['windows_sha256']==checksum(directory/'windows.csv')
    return {**{k:r[k] for k in (*KEYS,'trace','requests','external','redeploy')},
            'source':'archived physical windows','source_sha256':checksum(directory/'summary.json'),
            'window_sha256':r['windows_sha256']}


def old_offdiag(root,seed,case,d,s):
    path=root/'early'/f'{case}_{seed}_dt{d}_s{s}.json'
    manifest=get(Path(__file__).with_name('ds_attribution_early_sources.json'))
    assert checksum(path)==manifest['original_summary_sha256'][path.name]
    r=get(path)
    assert (r['seed'],r['case'],r['dt_gs'],r['s_gs'])==(seed,case,d,s)
    assert r['dt_weights']==checksum(snapshot(root,seed,d)) and r['s_weights']==checksum(snapshot(root,seed,s))
    ref=original(root,seed,case,0)
    assert all(r[k]==ref[k] for k in ('trace','requests','external'))
    if r['censored']!=0:
        raise ValueError('Unobserved terminal backlog in an archived early off-diagonal; must reproduce physically')
    # Native simulator has no drop channel; zero censored at all cohort deadlines implies no work
    # can remain after the physical final deadline. The archived command count was not recorded.
    return {**{k:r[k] for k in ('reward','mean_ms','p99_ms','fee','severe','censored','trace','requests','external')},
            'dropped':0,'terminal':0,'redeploy':None,'source':'archived physical aggregate',
            'source_sha256':checksum(path),'window_sha256':None}


def late_run(root,out,seed,case,d,s,t=32):
    if t not in (32,704):
        raise ValueError('Unexpected timing checkpoint')
    work=out/'late'/f'{case}_{seed}_D{d}_S{s}_T{t}'
    path=work/'summary.json'
    weights={name:checksum(snapshot(root,seed,g)) for name,g in [('d',d),('s',s),('t',t)]}
    refdir=root/'frozen'/f'native_{seed}_32_{case}'
    ref=original(root,seed,case,32)
    if path.exists():
        saved=get(path)
        if saved['weights']!=weights or saved['window_sha256']!=checksum(work/'windows.csv'):
            raise ValueError('Existing crossover evidence differs')
        return saved
    work.mkdir(parents=True,exist_ok=True)
    learner=restored(snapshot(root,seed,32))[0]
    later=restored(snapshot(root,seed,704))[0]
    assert learner.cfg.d_actor==later.cfg.d_actor and learner.d.specification()==later.d.specification()
    # The native evaluator obtains the actual timing command from T before physics.step.
    if t==704:
        learner.t=later.t
    if d==704:
        learner.d=later.d
    if s==704:
        learner.s=later.s
    assert learner.seed==seed and learner.s.seed==seed
    es,index,count=CASES[case]
    native.ROOT=out/'private'/case
    demand=make_case(es,'test',index,h=168)
    with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
        result=physical_evaluation(learner,demand,native.read('runs/results/EXP112/protocol.json')['candidate'],periods=count)
    assert result['complete_episode'] and not result['train'] and not result['new_T_updates'] and len(result['rows'])==168
    ext=result['external_step_hashes']
    m=result['metrics']
    assert (result['trace_hash'],encode_hashes(ext),m['requests'])==(ref['trace'],ref['external'],ref['requests'])
    with (refdir/'windows.csv').open(newline='') as f:
        original_rows=list(csv.DictReader(f))
    with (work/'windows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,WINDOW_COLUMNS,extrasaction='ignore');writer.writeheader()
        for previous,row,e in zip(original_rows,result['rows'],ext,strict=True):
            assert (previous['trace_sha256'],previous['external_sha256'],int(previous['requests']))==(row['trace_sha256'],e,row['requests'])
            writer.writerow(dict(**row,external_sha256=e))
    entry=dict(seed=seed,case=case,d_gs=d,s_gs=s,t_gs=t,weights=weights,reward=m['reward'],
               mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],fee=m['total'],
               severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'],
               requests=m['requests'],trace=result['trace_hash'],external=encode_hashes(ext),redeploy=m['redeploy'],
               source='new physical windows',window_sha256=checksum(work/'windows.csv'),source_sha256=None)
    put(path,entry)
    print('fixed T',t,case,seed,d,s,entry['reward'],flush=True)
    return entry


def verify_late(root,out):
    cells={}
    for p in sorted((out/'late').glob('*/summary.json')):
        r=get(p)
        f=p.parent/'windows.csv'
        with f.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        baseline=root/'frozen'/f"native_{r['seed']}_32_{r['case']}"/'windows.csv'
        with baseline.open(newline='') as stream:
            base=list(csv.DictReader(stream))
        assert len(base)==len(rows)==168 and [int(a['period']) for a in rows]==list(range(1,169))
        keys=('trace_sha256','external_sha256','requests','period')
        assert all(tuple(a[k] for k in keys)==tuple(b[k] for k in keys) for a,b in zip(rows,base,strict=True))
        assert checksum(f)==r['window_sha256']
        n=sum(int(a['requests']) for a in rows)
        observed=dict(reward=sum(float(a['reward_raw']) for a in rows)/168,
                      mean_ms=1000*sum(int(a['requests'])*float(a['e2e_penalized']) for a in rows)/n,
                      fee=sum(float(a['holding_cost'])+float(a['switch_cost']) for a in rows),
                      severe=sum(float(a['reward_raw'])<=-20 for a in rows),
                      censored=sum(int(a['censored']) for a in rows),dropped=sum(int(a['drops']) for a in rows),
                      redeploy=sum(a['action']=='REDEPLOY' for a in rows))
        assert all(math.isclose(v,r[k],rel_tol=1e-10,abs_tol=1e-8) for k,v in observed.items())
        cells[p.parent.name]=dict(summary_sha256=checksum(p),window_sha256=checksum(f),requests=n,
                                  weights=r['weights'],redeploy=r['redeploy'])
    assert len(cells)==12
    return cells


def accumulate(root,out,seed,case,start,end,cells):
    ref=original(root,seed,case,start)
    full=original(root,seed,case,end)
    rows=[]
    for (d,s),r in cells.items():
        assert all(r[k]==ref[k] for k in ('trace','external','requests'))
        rows.append(dict(seed=seed,case=case,phase=f'{start}-{end}',D_GS=d,S_GS=s,T_GS=start,
                         **{k:r[k] for k in (*KEYS,'redeploy','requests','trace','external','source','source_sha256','window_sha256')}))
    effects=[]
    for metric in KEYS:
        y00=cells[start,start][metric]
        y10=cells[end,start][metric]
        y01=cells[start,end][metric]
        y11=cells[end,end][metric]
        D=.5*((y10-y00)+(y11-y01))
        S=.5*((y01-y00)+(y11-y10))
        timing=full[metric]-y11
        assert math.isclose(D+S+timing,full[metric]-y00,abs_tol=1e-8,rel_tol=1e-10)
        effects.append(dict(seed=seed,case=case,phase=f'{start}-{end}',T_fixed=start,metric=metric,base=y00,
                            D_only=y10,S_only=y01,D_and_S=y11,actual_full_endpoint=full[metric],
                            D_Shapley=D,S_Shapley=S,interaction=y11-y10-y01+y00,
                            conditional_T_increment=timing,actual_total=full[metric]-y00))
    return rows,effects


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path,help='Native original snapshots and previously verified frozen evidence')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--case-only',choices=STREAMS,help='Only execute the disjoint late work for one stream')
    p.add_argument('--verify-only',action='store_true',help='Require every physical cell to exist before checking')
    a=p.parse_args();root,out=a.root.resolve(),a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.verify_only and len(list((out/'late').glob('*/summary.json')))!=12:
        raise ValueError('Missing late physical crossover cells')
    prepare();torch.set_num_threads(1);native.install('multi')
    native.ROOT=out/'private'
    if a.case_only:
        case=a.case_only
        for seed in SEEDS:
            late={(32,32):original(root,seed,case,32)}
            for d,s in ((704,32),(32,704),(704,704)):
                late[d,s]=late_run(root,out,seed,case,d,s)
            _,effects=accumulate(root,out,seed,case,32,704,late)
            csv_out(out/f'late_{seed}_{case}.csv',effects)
        return
    all_rows=[];all_effects=[]
    proofs=[early_T(root,seed) for seed in SEEDS]
    put(out/'early_t_equivalence.json',proofs)
    for seed in SEEDS:
        for case in STREAMS:
            early={(0,0):original(root,seed,case,0),(32,32):original(root,seed,case,32),
                   (0,32):old_offdiag(root,seed,case,0,32),(32,0):old_offdiag(root,seed,case,32,0)}
            rows,effects=accumulate(root,out,seed,case,0,32,early)
            all_rows.extend(rows);all_effects.extend(effects)
    csv_out(out/'early_cells.csv',all_rows);csv_out(out/'early_shapley.csv',all_effects)
    for seed in SEEDS:
        for case in STREAMS:
            late={(32,32):original(root,seed,case,32)}
            for d,s in ((704,32),(32,704),(704,704)):
                late[d,s]=late_run(root,out,seed,case,d,s)
            rows,effects=accumulate(root,out,seed,case,32,704,late)
            all_rows.extend(rows);all_effects.extend(effects)
    csv_out(out/'cells.csv',all_rows);csv_out(out/'shapley.csv',all_effects)
    put(out/'verification.json',dict(late_cell_evidence=verify_late(root,out),seeds=SEEDS,cases=STREAMS,complete_factorial_cells=32,
                                     new_frozen_episodes=12,new_matched_windows=2016,
                                     reused_early_aggregate_cells=8,reused_early_window_ledgers=8,
                                     deduplicated_late_starts=4,metrics=KEYS,rows=len(all_effects)))


if __name__=='__main__':
    main()
