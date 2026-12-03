"""Zero-physics evidence for EXP112 Seed17 T.base.1 safety stop. No resume."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import torch
from scripts import exp112_run as r
from scripts import exp112_engine as e
from edge_joint.lifecycle_recovery import assert_no_uncommitted_work

def main():
    torch.set_num_threads(1);p=r.register();r.verify(p);c=e.c;root=e.ROOT/'seed20261117'
    out=e.ROOT/'training_stop_audit';out.mkdir(exist_ok=True)
    files=[e.ROOT/'physical_budget.json',e.ROOT/'attempts.jsonl',e.ROOT/'gradient_attempts.jsonl',
           root/'states/current.pkl',root/'models/last.pt',root/'models/pending.pt']
    before={str(f):c.sha(f) for f in files}
    s=e.physical.load_state(root/'states/current.pkl',p)
    assert_no_uncommitted_work(s,e.ROOT)
    assert s['job']=='T.base.1' and s['next_period']==71 and s['sim'].now==1680
    assert e.physical.identity(s)==s['fingerprint']
    L=s['L'];action_count=L.s.actions
    L.s.actions=s['initial_S_actions'];assert c.digest(c.legacy.ds_state(L))==s['source_DS'];L.s.actions=action_count
    settled=s['rows'][:-1];last=s['rows'][-1]
    assert [x['period'] for x in settled]==list(range(1,70)) and 'reward_raw' not in last
    assert e.old.persistent_failure(settled)=='three_consecutive_severe_or_large_censor_with_growing_backlog'
    points=[]
    for z in s['rows'][-12:]:
        a=z['timing_audit'];q=z['q_centered']
        points.append(dict(period=z['period'],action=z['t_action'],explored=z['t_explored'],epsilon=z['t_epsilon'],
            q_keep=q[0],q_redeploy=q[1],greedy_action=int(np.argmax(q)),reward=z.get('reward_raw'),
            requests=z.get('requests'),censored=z.get('censored'),backlog=z['backlog_out'],
            pressure_old_max=max(a['pressure_old']),pressure_candidate_max=max(a['pressure_new']),
            updates=z['T_updates_at_action'],demand_rate=z['demand_rate'],active_users=z['lifecycle']['active_users']))
    logs=[json.loads(line) for line in (root/'updates/T.base.1.jsonl').read_text(encoding='utf8').splitlines()]
    assert max(x['period'] for x in logs)==64 and L.t.updates==334
    failures=[t for t in L.t.replay.data if t.world==s['case']['id'] and t.period in (68,69,70)]
    assert len(failures)==3
    assert all(t.ds_version==L.t.current_version for t in L.t.replay.data)
    failure_indices={i for i,t in enumerate(L.t.replay.data) if t in failures}
    sampled=sum(i in failure_indices for log in logs for i in log['indices'])
    assert sampled==0
    assert sum(t.released_N for t in s['trans'])==sum(z['requests'] for z in settled)
    assert np.isclose(sum(t.released_P for t in s['trans']),sum(sum(z['penalized_delays']) for z in settled))
    assert all(np.isfinite(z['reward_raw']) for z in settled)
    assert np.isfinite(s['prepared']['x']).all()
    resource_errors={k:max(z[k] for z in s['rows']) for k in ('conservation_error','capacity_error')}
    assert before=={str(f):c.sha(f) for f in files}
    report=dict(at=c.now().isoformat(),protocol=c.r.fp(p),source_sha256=before,
        next_period=s['next_period'],sim_time=s['sim'].now,physical_snapshot_verified=True,execution_ledger_exact=True,
        frozen_DS_verified=True,replay_version_verified=True,settled_credit_conserved=True,
        seed17_T_updates=L.t.updates,unique_transitions=len(L.t.replay),batch_new=s['batch_new'],
        last_update_period=64,next_scheduled_update_period=72,failed_credit_transitions=len(failures),
        failed_credit_sampled_count=sampled,resource_errors=resource_errors,
        inflight=s['sim'].active_requests,points=points,additional_gs=0,additional_gradients=0,
        conclusion='Real finite performance failure; three-step stop preceded the next scheduled eight-step learning update. Further learning recovery is unproven. No policy, physics, threshold, or state changed.')
    c.write(out/'audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','points')},ensure_ascii=False))

if __name__=='__main__':main()
