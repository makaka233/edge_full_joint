"""Zero-physics checks and final accounting; never updates a network."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import subprocess
import numpy as np
import torch
from scripts import exp105_common as c
from scripts import exp105_run as run


def zero(p):
    run.verify(p);e=c.Engine(run.ROOT,p);L,_=e.load('start')
    z=c.read('runs/results/EXP102/compact/eval.0.initial.T.json');errors=[];matches=[]
    for row in z['rows'][1:]:
        obs=list(row['timing_observation'])
        if len(obs)==53:obs.append((169-row['period'])/167)
        assert len(obs)==54 and np.isclose(obs[-1],(169-row['period'])/167)
        with torch.no_grad():q=L.t.online(torch.tensor([obs],dtype=torch.float32))[0].numpy()
        old=np.array(row['q_centered']);assert np.allclose(q,old,atol=1e-6,rtol=1e-5)
        errors.append(float(np.max(np.abs(q-old))));matches.append(int(np.argmax(q))==row['t_action'])
    assert all(matches)
    b=L.t.b;u=np.array([-.2,-.3,-.4]);h=np.array([3,2,1]);done=np.array([False,False,True]);qn=np.array([.1,.2,0.])
    assert np.allclose(u-b+(~done)*qn,u+(~done)*(qn+(h-1)*b)-h*b)
    assert np.isclose(b,p['scales']['b0']) and L.t.lam==1
    a=c.read('runs/results/EXP104/episodes/A_eval.2h.json');rows=a['rows'];raw=a['raw_components']
    assert sorted(k for row in rows for k in row['released_cohorts'])==list(range(1,169))
    assert sum(t['released_N'] for t in raw)==a['metrics']['requests']
    assert np.isclose(sum(t['released_P'] for t in raw),a['metrics']['penalized_sum'])
    assert all(t['credit_available_micro']>=24*(t['period']-1)+8 for t in raw)
    out=dict(passed=True,physical_gs=0,gradient_updates=0,source_Q_max_error=max(errors),source_action_match=sum(matches)/len(matches),
             finite_centering=True,cohort_credit_conserved=True,source_identity_verified=True,started=c.now().isoformat())
    c.write(run.ROOT/'zero_physics_checks.json',out);print(json.dumps(out))


def final(p):
    run.verify(p);root=run.ROOT;e=c.Engine(root,p);b=e.budget()
    records=[json.loads(s) for s in (root/'attempts.jsonl').read_text(encoding='utf8').splitlines()]
    assert sum(z['start'] for z in records)==b['attempted']
    assert sum(not z['start'] for z in records)==b['completed']
    assert sum(z['tail'] for z in records if z['start'])==b['tail_attempted']
    assert sum(z['tail'] for z in records if not z['start'])==b['tail_completed']
    checked=[]
    for f in sorted((root/'episodes').glob('*.json')):
        z=c.read(f);m=z['metrics'];rr=z['rows'];n=sum(r['requests'] for r in rr);P=sum(sum(r['penalized_delays']) for r in rr)
        assert n==m['requests'] and np.isclose(P,m['penalized_sum'])
        assert np.isclose(sum(r['reward_raw'] for r in rr),m['reward_sum'])
        assert np.isclose(sum(r['holding_cost']+r['switch_cost'] for r in rr),m['total'])
        recomputed=c.legacy.statistics(rr,z['ledger'],m['terminal'])
        for k in ('task_e2e','task_penalized','p99','completed_p99','changes','holding','switch','total','censored','dropped','terminal','severe'):
            assert np.isclose(recomputed[k],m[k]),(f,k)
        if 'raw_components' in z:
            assert sorted(k for r in rr for k in r['released_cohorts'])==list(range(1,169))
            assert np.isclose(sum(t['released_P'] for t in z['raw_components']),P)
            assert sum(t['released_N'] for t in z['raw_components'])==n
            assert abs(z['credit_error'])<1e-8
        checked.append(f.stem)
    checkpoints={}
    for name in ('start','T1','DS2','last'):
        f=root/f'models/{name}.pt'
        if f.exists():
            L,state=e.load(name);checkpoints[name]=state
            assert c.digest(L.state())==c.digest(state['state'])
    def ds(s):return {k:v for k,v in s.items() if k not in ('t','rng','hashes')}
    frozen={}
    if 'T1' in checkpoints:
        frozen['T1_DS_full_state']=c.digest(ds(checkpoints['start']['state']))==c.digest(ds(checkpoints['T1']['state']))
    if 'DS2' in checkpoints:
        frozen['DS2_T_full_state']=c.digest(checkpoints['T1']['state']['t'])==c.digest(checkpoints['DS2']['state']['t'])
    if 'last' in checkpoints:
        frozen['T2_DS_full_state']=c.digest(ds(checkpoints['DS2']['state']))==c.digest(ds(checkpoints['last']['state']))
    assert all(frozen.values())
    completed=c.read(root/'completion_receipt.json')['status']=='completed'
    if completed:
        assert b['attempted']==b['completed']==2096 and b['tail_completed']==264
        for k,n in p['formal_updates'].items():assert b[k]==n
        for k,n in p['engineering_updates'].items():assert b['engineering_'+k]==n
        assert len(checked)==32
        tests=[c.read(root/f'episodes/test.{name}.json') for name in p['evaluation_matrix']]
        stream=lambda z:[[v[k] for k in ('id','arrival','service','access')] for v in z['ledger']]
        assert all(stream(z)==stream(tests[0]) for z in tests)
        assert tests[0]['rows'][0]['active_matrix']==tests[1]['rows'][0]['active_matrix']
        assert tests[2]['rows'][0]['active_matrix']==tests[3]['rows'][0]['active_matrix']
        assert tests[4]['rows'][0]['active_matrix']==tests[5]['rows'][0]['active_matrix']
    files=list((root/'models').glob('*.pt'))+list((root/'episodes').glob('*.json'))+list((root/'prefix').glob('*.jsonl'))
    files+=list((root/'entry_smoke/models').glob('*.pt'))+list((root/'entry_smoke/episodes').glob('*.json'))+list((root/'entry_smoke/prefix').glob('*.jsonl'))
    c.write(root/'local_artifacts_manifest.json',dict(files=[dict(path=str(f.resolve()),bytes=f.stat().st_size,sha256=c.sha(f)) for f in files],uploaded=False))
    out=dict(passed=True,execution_complete=completed,budget=b,metrics_recomputed=checked,freeze_checks=frozen,
             source_files_unchanged=True,full_state_roundtrip=True,new_long_training_executed=False,
             entry_smoke=c.read(root/'entry_smoke/result.json') if (root/'entry_smoke/result.json').exists() else None,
             at=c.now().isoformat(),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    c.write(root/'completion_audit.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('entry_smoke','metrics_recomputed')}))


if __name__=='__main__':
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['zero','final'],required=True);a=ap.parse_args()
    p=c.read(run.ROOT/'protocol.json');(zero if a.phase=='zero' else final)(p)
