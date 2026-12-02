"""Explicit 2-GS engineering continuation proof, from discarded smoke state only."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import torch
from scripts import exp112_engine as e
from edge_joint.lifecycle_recovery import formula_check,assert_no_uncommitted_work
from edge_joint.adaptive_storage import random_state,restore_random,run_lock
c=e.c;ROOT=e.ROOT

def run(p):
    receipt=ROOT/'recovery_check.json'
    if receipt.exists():return c.read(receipt)
    root=ROOT/'recovery_check';eng=e.Engine(root,p);tick=time.perf_counter();before=eng.budget()
    old=c.read(ROOT/'preparation_revisions/002/protocol.json')
    rng=random_state();state=e.physical.load_state(ROOT/'smoke/states/current.pkl',old)
    assert state['next_period']==73
    # Source is checked under its ORIGINAL identity, then copied for disposable engineering.
    state['L'].s.actions=state['initial_S_actions']
    eng.save(state['L'],'roundtrip');L,_=eng.load('roundtrip')
    assert c.digest(L.state())==c.digest(state['L'].state())
    e.physical.save_state(root/'states/source.pkl',state,p)
    r=e.physical.load_state(root/'states/source.pkl',p);assert_no_uncommitted_work(r,ROOT)
    guard=formula_check(ROOT);restore_random(rng)
    saved={k:getattr(e.physical,k) for k in ('ROOT','charge','record_gradient','save_state','append')}
    results=[]
    try:
        e.physical.ROOT=root
        e.physical.charge=lambda name,period,start,tail=0,**kw:eng.charge(p,name,period,start,tail,**kw)
        e.physical.record_gradient=lambda *args:(_ for _ in ()).throw(AssertionError('No gradients allowed in continuation probe'))
        # Source.pkl stays immutable; branch snapshots use their distinct output filenames.
        for name in ('resume.A','resume.B'):
            s=e.physical.load_state(root/'states/source.pkl',p);u=s['L'].t.updates
            z=e.physical.execute(p,s,name,73,train=False)
            assert s['L'].t.updates==u
            results.append(dict(physics=e.physical.physical_fingerprint(s['e'],s['sim'],s['ctx']),
                row=s['unsettled_last_row'] if 'unsettled_last_row' in s else s['rows'][-1],hashes=s['L'].hashes()))
        assert results[0]['physics']==results[1]['physics'] and results[0]['hashes']==results[1]['hashes']
        assert results[0]['row']['trace_sha256']==results[1]['row']['trace_sha256']
        after=eng.budget();assert after['completed']-before['completed']==2
        assert all(after[k]==before[k] for k in ('D','baseline','S','T','engineering_T'))
        z=dict(passed=True,physical_gs=2,new_gradients=0,models_optimizer_replay_rng_roundtrip=True,
               full_physics_fingerprint_roundtrip=True,next_physics_and_request_stream_exact=True,
               source_original_protocol=c.r.fp(old),destination_protocol=c.r.fp(p),source_was_discarded_smoke=True,
               guard=guard,wall_seconds=time.perf_counter()-tick,ending_physics=results[0]['physics'])
        c.write(receipt,z);return z
    finally:
        for k,v in saved.items():setattr(e.physical,k,v)
        restore_random(rng)
        e.physical.append(ROOT/'sessions.jsonl',dict(kind='recovery_verification',seconds=time.perf_counter()-tick,at=c.now().isoformat()))

if __name__=='__main__':
    torch.set_num_threads(1)
    with run_lock(ROOT):print(run(c.read(ROOT/'protocol.json')))
