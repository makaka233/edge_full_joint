"""One-time explicit authorization to resume the audited EXP112 training state."""
from pathlib import Path
import shutil
from scripts import exp112_engine as e
from edge_joint.lifecycle_recovery import assert_no_uncommitted_work

c=e.c;ROOT=e.ROOT;DIR=ROOT/'training_safety_revision'
CHANGED={'scripts/exp112_engine.py','scripts/exp112_run.py','scripts/exp112_report.py'}
ADDED={'scripts/exp112_training_resume.py','scripts/exp112_training_safety.py','scripts/exp112_training_stop_audit.py'}

def verify_revision(p):
    a=c.read(ROOT/'evaluation_repair/revision.json');b=c.read(ROOT/'checkpoint_repair/revision.json');z=c.read(DIR/'revision.json')
    assert z['protocol_sha256']==b['protocol_sha256']==a['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert z['protocol_identity']==b['protocol_identity']==a['protocol_identity']==c.r.fp(p)
    assert b['parent_revision']==c.sha(ROOT/'evaluation_repair/revision.json') and z['parent_revision']==c.sha(ROOT/'checkpoint_repair/revision.json')
    assert c.sha('scripts/exp112_eval_repair.py')==a['recovery_script_sha256']
    for f,h in b['added'].items():assert c.sha(f)==h
    assert set(z['changes'])==CHANGED and set(z['added'])==ADDED
    for f,h in z['changes'].items():
        assert a['changes'][f]['before']==p['dependencies'][f]
        assert b['changes'][f]['before']==a['changes'][f]['after']
        assert h['before']==b['changes'][f]['after'] and h['after']==c.sha(f),f
    for f,h in z['added'].items():assert c.sha(f)==h,f
    assert z['window']==16 and z['scope']=='T continuous training only'
    return {f:h['after'] for f,h in z['changes'].items()}

def authorized_resume(p):
    f=DIR/'authorization.json'
    if not f.exists():return False
    a=c.read(f)
    return a['complete'] and a['protocol']==c.r.fp(p) and a['revision']==c.sha(DIR/'revision.json') and a['stop_sha256']==c.sha(ROOT/'stopped.json')

def authorize(p):
    verify_revision(p)
    if (DIR/'authorization.json').exists():assert authorized_resume(p);return
    stop=c.read(ROOT/'stopped.json')
    assert stop['status']=='safety_stop' and stop['seed']==20261117 and stop['error']=='three_consecutive_severe_or_large_censor_with_growing_backlog'
    audit=c.read(ROOT/'training_stop_audit/audit.json')
    for f,h in audit['source_sha256'].items():assert c.sha(f)==h,f
    from scripts.exp112_training_safety import checks,persistent_failure
    test=checks();c.write(DIR/'checks.json',test)
    root=ROOT/'seed20261117';s=e.physical.load_state(root/'states/current.pkl',p)
    assert s['job']=='T.base.1' and s['next_period']==71
    assert_no_uncommitted_work(s,ROOT)
    assert e.physical.identity(s)==s['fingerprint'] and persistent_failure(s['rows']) is None
    assert s['L'].t.updates==334 and s['batch_new']==6
    original=DIR/'original';original.mkdir(parents=True,exist_ok=True)
    preserved={}
    for name in ('stopped.json','completion_receipt.json','supervisor_error.json','progress.json','worker_progress.json','attempts.jsonl','gradient_attempts.jsonl','physical_budget.json','formal_started.json'):
        f=ROOT/name;dest=original/name
        if not dest.exists():shutil.copy2(f,dest)
        assert c.sha(f)==c.sha(dest);preserved[name]=c.sha(f)
    for name in ('current.pkl','current.json'):
        src=root/'states'/name;dest=original/name
        if not dest.exists():shutil.copy2(src,dest)
        assert c.sha(src)==c.sha(dest)
    assert all(c.sha(f)==h for f,h in audit['source_sha256'].items())
    c.write(DIR/'authorization.json',dict(complete=True,protocol=c.r.fp(p),revision=c.sha(DIR/'revision.json'),
        stop_sha256=preserved['stopped.json'],original_hashes=preserved,snapshot_sha256=c.sha(root/'states/current.pkl'),
        snapshot_identity=s['fingerprint'],next_period=71,additional_gs=0,additional_gradients=0,
        counts=s['L'].counts(),pending_batch=s['batch_new'],at=c.now().isoformat(),
        authority='Explicit user reply: 授权修改停止窗口并续训',
        performance_repair_proven=False,original_three_step_failure_retained=True))
    print('Unchanged physical snapshot, pending credit, Replay and RNG ready at period71.')
