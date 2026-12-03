"""Audited recovery of Seed17's completed DS.base.297, without replaying learning."""
import hashlib
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path
from scripts import exp112_engine as e

c=e.c;ROOT=e.ROOT;DIR=ROOT/'checkpoint_repair';SEED=20261117;JOB='DS.base.297'
CHANGED={'scripts/exp112_engine.py','scripts/exp112_run.py','scripts/exp112_report.py'}
ADDED={'scripts/exp112_checkpoint_io.py','scripts/exp112_checkpoint_repair.py'}

def verify_revision(p):
    first=c.read(ROOT/'evaluation_repair/revision.json');r=c.read(DIR/'revision.json')
    assert r['parent_revision']==c.sha(ROOT/'evaluation_repair/revision.json')
    assert r['protocol_sha256']==first['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert r['protocol_identity']==first['protocol_identity']==c.r.fp(p)
    assert set(r['changes'])==CHANGED and set(r['added'])==ADDED
    assert c.sha('scripts/exp112_eval_repair.py')==first['recovery_script_sha256']
    for f,h in first['changes'].items():assert h['before']==p['dependencies'][f]
    for f,h in r['changes'].items():
        assert h['before']==first['changes'][f]['after'] and c.sha(f)==h['after'],f
    for f,h in r['added'].items():assert c.sha(f)==h,f
    return {f:h['after'] for f,h in r['changes'].items()}

def authorized_resume(p):
    if not (DIR/'recovery.json').exists():return False
    a=c.read(DIR/'recovery.json')
    return (a['complete'] and a['protocol']==c.r.fp(p) and a['revision']==c.sha(DIR/'revision.json')
            and a['original_stop_sha256']==c.sha(ROOT/'stopped.json'))

def original_result(z):
    raw=deepcopy(z)
    # Exact inverse of EXP112.annotate; original true completion fields already existed.
    for k in ('user_trace_hash','execution_revision'):raw.pop(k)
    for row in raw['rows']:
        for k in ('cpu_utilization_mean','cpu_utilization_max'):row.pop(k,None)
    for q in raw['ledger']:q.pop('user')
    return json.dumps(raw,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')

def recover(p):
    verify_revision(p)
    if (DIR/'recovery.json').exists():assert authorized_resume(p);return
    stop=c.read(ROOT/'stopped.json')
    assert stop['status']=='error' and stop['seed']==SEED
    assert 'PermissionError: [WinError 5]' in stop['trace'] and '.pending.pt.tmp' in stop['trace']
    root=ROOT/f'seed{SEED}';eng=e.Engine(root,p);budget=eng.budget()
    transaction=c.read(root/'transaction.json');assert transaction['job']==JOB and not transaction['committed']
    old,meta=eng.load('last');L,pending=eng.load('pending')
    assert JOB not in meta['done'] and 'DS.base.296' in meta['done'] and meta['origin']=='random'
    assert pending['job']==JOB and pending['complete_job'] and pending['seed']==SEED
    z=c.read(root/f'episodes/{JOB}.json');light=c.read(root/f'compact/{JOB}.json')
    assert z['protocol']==c.r.fp(p) and z['seed']==SEED and z['run']==JOB
    assert z['case']==next(x for x in p['cases'] if x['seed']==SEED and x['part']=='DS' and x['index']==297)
    assert z['before']==old.hashes() and z['after']==L.hashes()==pending['state']['hashes']
    assert z['counts']==L.counts()
    assert L.counts()['D']==L.counts()['baseline']==298 and L.counts()['S']==19072 and L.counts()['T']==0
    assert z['updates']==dict(D=1,baseline=1,S=64,T=0)
    assert z['true_terminal'] and not z['bootstrap_used'] and z['T_frozen']
    assert c.digest(pending['state']['t'])==c.digest(meta['state']['t'])
    original=original_result(z)
    assert hashlib.sha256(original).hexdigest()==pending['result_sha256'],'Cannot bind pending to original result'
    rows=z['rows'];ledger=z['ledger']
    assert [r['period'] for r in rows]==list(range(1,9))
    assert rows[-1]['end']==192 and rows[-1]['score_deadline']==200
    assert len(ledger)==len({q['id'] for q in ledger})==z['metrics']['requests']
    recalculated=e.physical.timing.statistics(rows,ledger,sum(q['finish'] is None for q in ledger))
    for k in ('requests','completed','task_completed_sum','penalized_sum','task_e2e','task_penalized','reward_sum',
              'p99','censored','dropped','terminal','severe','holding','switch','total'):
        assert math.isclose(recalculated[k],z['metrics'][k],rel_tol=1e-10,abs_tol=1e-8),k
    assert light['metrics']==z['metrics']
    arrivals=[a for r in rows for a in r['arriving_users']]
    assert z['user_trace_hash']==c.r.fp([[a[0],a[3],a[2],a[1]] for a in arrivals])
    by_time={(a[3],a[1],a[2]):a[0] for a in arrivals}
    assert len(by_time)==len(ledger) and all(q['user']==by_time[(q['arrival'],q['access'],q['service'])] for q in ledger)
    attempts=[json.loads(s) for s in (ROOT/'attempts.jsonl').read_text(encoding='utf8').splitlines()]
    attempts=[a for a in attempts if a['run']==JOB and a['seed']==SEED]
    for start in (True,False):
        a=[x for x in attempts if x['start']==start]
        assert [x['period'] for x in a]==list(range(1,9)) and sum(x['tail'] for x in a)==8
    gradients=[json.loads(s) for s in (ROOT/'gradient_attempts.jsonl').read_text(encoding='utf8').splitlines()]
    gradients=[g for g in gradients if g['run']==JOB and g['root']==str(root)]
    assert {k:sum(g['counts'].get(k,0) for g in gradients) for k in ('D','baseline','S','T')}==z['updates']
    assert e.old.persistent_failure(rows) is None
    archive=DIR/'original';archive.mkdir(parents=True,exist_ok=True)
    originals={}
    for name in ('stopped.json','completion_receipt.json','supervisor_error.json','progress.json','worker_progress.json',
                 'physical_budget.json','attempts.jsonl','gradient_attempts.jsonl','formal_started.json','local_manifest.json'):
        src=ROOT/name;dest=archive/name
        if not dest.exists():shutil.copy2(src,dest)
        assert c.sha(src)==c.sha(dest);originals[name]=c.sha(src)
    for name in ('last','pending'):
        dest=archive/f'seed17.{name}.before.pt'
        if not dest.exists():shutil.copy2(root/f'models/{name}.pt',dest)
        assert c.sha(dest)==c.sha(root/f'models/{name}.pt')
    (archive/'DS.base.297.pre_annotation.json').write_bytes(original)
    before_state=c.digest(L.state());assert before_state==c.digest(pending['state'])
    seed13=ROOT/'seed20261113';protected={str(f):c.sha(f) for f in [seed13/'models/last.pt',seed13/'completion.json']}
    plan=dict(protocol=c.r.fp(p),revision=c.sha(DIR/'revision.json'),original_stop_sha256=originals['stopped.json'],
        original_hashes=originals,source_pending_sha256=c.sha(root/'models/pending.pt'),learning_state_digest=before_state,
        result_sha256=c.sha(root/f'episodes/{JOB}.json'),pre_annotation_sha256=pending['result_sha256'],
        protected_seed13=protected,budget_before=budget,counts=L.counts(),additional_gs=0,additional_gradients=0)
    c.write(DIR/'verified_before_commit.json',plan)
    extra={k:v for k,v in meta.items() if k not in ('identity','seed','state','done','execution_revision','checkpoint_io_revision')}
    eng.save(L,'last',done=sorted(set(meta['done'])|{JOB}),**extra)
    check,committed=eng.load('last')
    assert c.digest(check.state())==before_state and JOB in committed['done']
    assert eng.budget()==budget and all(c.sha(f)==h for f,h in protected.items())
    assert originals['attempts.jsonl']==c.sha(ROOT/'attempts.jsonl') and originals['gradient_attempts.jsonl']==c.sha(ROOT/'gradient_attempts.jsonl')
    c.write(root/'transaction.json',dict(job=JOB,committed=True,recovery='checkpoint_repair',at=c.now().isoformat()))
    c.write(DIR/'recovery.json',dict(**plan,complete=True,budget_after=eng.budget(),checkpoint_after_sha256=c.sha(root/'models/last.pt'),
        optimizer_target_replay_rng_roundtrip=True,at=c.now().isoformat()))
    c.write(ROOT/'progress.json',dict(status='ready_to_resume',seed=SEED,last_committed=JOB,counts=L.counts(),budget=budget,at=c.now().isoformat()))
