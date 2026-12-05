"""One-off, zero-physics recovery of the fully settled EXP112 KEEP evaluation."""
from pathlib import Path
import json
import math
import shutil
import torch
from scripts import exp112_engine as e
from edge_joint.constrained_timing import fingerprint

c=e.c; ROOT=e.ROOT; REPAIR=ROOT/'evaluation_repair'
JOB='test.1.keep'; SEED=20261113
ERROR=JOB+': three_consecutive_severe_or_large_censor_with_growing_backlog'
CHANGED={'scripts/exp112_engine.py','scripts/exp112_run.py','scripts/exp112_report.py'}

def verify_revision(p):
    f=REPAIR/'revision.json'
    if not f.exists():return {}
    r=c.read(f)
    assert r['protocol_sha256']==c.sha(ROOT/'protocol.json') and r['protocol_identity']==c.r.fp(p)
    assert set(r['changes'])==CHANGED
    for name,h in r['changes'].items():
        assert h['before']==p['dependencies'][name] and c.sha(name)==h['after']
    assert c.sha(__file__)==r['recovery_script_sha256']
    return {name:h['after'] for name,h in r['changes'].items()}

def authorized_resume(p):
    f=REPAIR/'recovery.json'
    if not f.exists():return False
    a=c.read(f)
    return (a['complete'] and a['protocol']==c.r.fp(p)
            and a['revision']==c.sha(REPAIR/'revision.json')
            and a['original_stop_sha256']==c.sha(ROOT/'stopped.json')
            and c.read(ROOT/'stopped.json')['error']==ERROR)

def recover(p):
    verify_revision(p)
    if (REPAIR/'recovery.json').exists():
        assert authorized_resume(p);return
    stop=c.read(ROOT/'stopped.json')
    assert stop['status']=='safety_stop' and stop['seed']==SEED and stop['error']==ERROR
    root=ROOT/f'seed{SEED}';eng=e.Engine(root,p)
    before=eng.budget();L,meta=eng.load('last');state_hash=c.digest(L.state())
    assert {k:L.counts()[k] for k in p['expected_updates_per_seed']}==p['expected_updates_per_seed']
    assert meta['origin']=='random' and 'test.1.24h' in meta['done']
    assert JOB not in meta['done']
    assert c.read(root/'transaction.json')==dict(job=JOB,committed=False,at='2026-12-03T01:29:50.708019+08:00')
    manifest=c.read(ROOT/'local_manifest.json');verified={}
    # Hash all committed episode evidence against the pre-repair archive manifest.
    for name in meta['done']:
        if name=='scales':continue
        path=root/f'episodes/{name}.json'
        h=c.sha(path);assert h==manifest[str(path)]['sha256'],str(path)
        verified[name]=h
    paths=[root/f'episodes/{JOB}.json',root/'models/last.pt']
    for path in paths:assert c.sha(path)==manifest[str(path)]['sha256']
    z=eng.cached(JOB);light=c.read(root/f'compact/{JOB}.json')
    assert z['complete_episode'] and z['physical_next_period']==169 and z['unsettled_last_row'] is None
    assert z['scored_periods']==list(range(1,169)) and len(z['rows'])==168
    assert z['stage']=='evaluation' and z['train'] is False and z['policy']=='keep'
    assert z['case']==next(x for x in p['cases'] if x['seed']==SEED and x['part']=='test' and x['index']==1)
    assert z['ds_version']==fingerprint(e.old.version(L,p))
    assert z['T_initial']==z['T_final']==e.physical.timing.ahash(L.t)
    assert z['T_updates']==3214 and z['new_T_updates']==0 and z['full_DS_state_frozen']
    assert z['terminal_semantics']=='true finite endpoint after8s tail'
    rows=z['rows'];ledger=z['ledger'];m=z['metrics']
    assert rows[-1]['terminated'] and rows[-1]['score_deadline']==4040 and rows[-1]['end']==4032
    assert len(ledger)==len({x['id'] for x in ledger})==m['requests']
    assert z['trace_hash']==c.r.fp([[r[k] for k in ('id','arrival','service','access')] for r in ledger])
    arrivals=[a for r in rows for a in r['arriving_users']]
    assert len(arrivals)==len(ledger)
    assert z['user_trace_hash']==c.r.fp([[a[0],a[3],a[2],a[1]] for a in arrivals])
    by_time={(a[3],a[1],a[2]):a[0] for a in arrivals}
    assert all(r['user']==by_time[(r['arrival'],r['access'],r['service'])] for r in ledger)
    for label in ('initial','last','2h','24h'):
        other=c.read(root/f'compact/test.1.{label}.json')
        assert other['user_trace_hash']==z['user_trace_hash'] and other['trace_hash']==z['trace_hash']
    recalculated=e.physical.timing.statistics(rows,ledger,sum(x['finish'] is None for x in ledger))
    for k in ('requests','completed','task_completed_sum','penalized_sum','task_e2e','task_penalized','reward_sum',
              'p99','completed_p99','censored','dropped','terminal','severe','initial','holding','switch','total','changes'):
        assert math.isclose(recalculated[k],m[k],rel_tol=1e-10,abs_tol=1e-8),k
    assert light['metrics']==m and [r['reward_raw'] for r in light['rows']]==[r['reward_raw'] for r in rows]
    attempts=[json.loads(s) for s in (ROOT/'attempts.jsonl').read_text(encoding='utf8').splitlines()]
    attempts=[r for r in attempts if r['run']==JOB and r['seed']==SEED]
    for start in (True,False):
        records=[x for x in attempts if x['start']==start]
        assert [x['period'] for x in records]==list(range(1,169))
        assert sum(x['tail'] for x in records)==8
    e.enforce_result_safety(z,False)
    # Performance failure must still stop TRAINING; numerical failures stop both.
    try:e.enforce_result_safety(z,True)
    except e.SafetyStop:pass
    else:raise AssertionError('Training safety was weakened')
    from copy import deepcopy
    bad=deepcopy(z);bad['rows'][0]['reward_raw']=float('nan')
    for train in (False,True):
        try:e.enforce_result_safety(bad,train)
        except e.SafetyStop:pass
        else:raise AssertionError('Nonfinite safety missing')
    archived=REPAIR/'original';archived.mkdir(parents=True,exist_ok=True)
    archive_hashes={}
    for name in ('stopped.json','completion_receipt.json','supervisor_error.json','progress.json','worker_progress.json',
                 'formal_started.json','physical_budget.json','attempts.jsonl','gradient_attempts.jsonl','local_manifest.json'):
        src=ROOT/name;dest=archived/name
        if not dest.exists():shutil.copy2(src,dest)
        assert c.sha(src)==c.sha(dest);archive_hashes[name]=c.sha(src)
    old_model=archived/'seed13.last.before.pt'
    if not old_model.exists():shutil.copy2(root/'models/last.pt',old_model)
    # Only commit the completed result. No simulator, optimizer, or RNG advancement.
    extra={k:v for k,v in meta.items() if k not in ('identity','seed','state','done','execution_revision')}
    eng.save(L,'last',done=sorted(set(meta['done'])|{JOB}),**extra)
    restored,new_meta=eng.load('last')
    assert c.digest(restored.state())==state_hash and JOB in new_meta['done']
    assert eng.budget()==before
    c.write(root/'transaction.json',dict(job=JOB,committed=True,at=c.now().isoformat(),recovery='evaluation_repair'))
    c.write(REPAIR/'recovery.json',dict(complete=True,protocol=c.r.fp(p),revision=c.sha(REPAIR/'revision.json'),
        original_stop_sha256=archive_hashes['stopped.json'],archive_sha256=archive_hashes,
        result_sha256=c.sha(paths[0]),checkpoint_before_sha256=c.sha(old_model),checkpoint_after_sha256=c.sha(root/'models/last.pt'),
        learning_state_digest=state_hash,verified_committed_results=verified,metrics=m,
        additional_gs=0,additional_gradients=0,budget_before=before,budget_after=eng.budget(),
        checks=['168 steps plus8s tail','request ledger and original Reward recomputed','same external streams',
                'DS/T identity','full optimizer/target/replay/RNG unchanged','training stop retained','evaluation nonfinite stop retained'],at=c.now().isoformat()))
    c.write(ROOT/'progress.json',dict(status='ready_to_resume',seed=SEED,last_committed=JOB,counts=L.counts(),budget=before,at=c.now().isoformat()))
