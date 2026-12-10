"""Guard physical trajectory identity and 74T promotion decisions."""
import json
from pathlib import Path
from research.MULTISCALE.audit_original_74 import audit
from research.MULTISCALE.stage5_summary import summarize


def write(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj)+'\n',encoding='utf-8')


def test_original_74_requires_real_counters_and_raw_t_timeline(tmp_path):
    w=tmp_path/'training/workers/paired/13'
    write(w/'finished.json',{'checkpoint_gs':176,'stopped':False,
         'counts':{'D':3,'S':120,'T':2}})
    write(w/'timing.0.jsonl',{'period':2,'reward_raw':-4.3,'e2e_penalized':.33,'action':'KEEP'})
    with (w/'timing.0.jsonl').open('a') as f:
        f.write(json.dumps({'period':3,'reward_raw':-4.1,'e2e_penalized':.29,'action':'REDEPLOY'})+'\n')
    z=audit(tmp_path,[13],raw_to=tmp_path/'copied')
    assert z['complete_original_74_integration'] is True
    assert z['new_multiscale_DST_convergence'] is False
    assert z['seeds'][0]['continuous_t_micro_trajectories'][0]['raw_reward_count']==2
    assert (tmp_path/'copied/13/timing.0.jsonl').read_bytes()==(w/'timing.0.jsonl').read_bytes()


def test_original_74_rejects_unordered_periods_even_when_counters_positive(tmp_path):
    w=tmp_path/'training/workers/paired/13'
    write(w/'finished.json',{'checkpoint_gs':176,'stopped':False,'counts':{'D':3,'S':120,'T':1}})
    write(w/'timing.0.jsonl',{'period':3,'reward_raw':-3.,'e2e_penalized':.3})
    with (w/'timing.0.jsonl').open('a') as f:
        f.write(json.dumps({'period':2,'reward_raw':-3.2,'e2e_penalized':.3})+'\n')
    assert audit(tmp_path,[13])['complete_original_74_integration'] is False


def test_original_74_rejects_missing_physically_executed_t_updates(tmp_path):
    w=tmp_path/'training/workers/paired/13'
    write(w/'finished.json',{'checkpoint_gs':176,'stopped':False,'counts':{'D':3,'S':120,'T':0}})
    write(w/'timing.0.jsonl',{'period':2,'reward_raw':-1.,'e2e_penalized':.2})
    assert not audit(tmp_path,[13])['complete_original_74_integration']


def test_stage5_summary_never_promotes_limited_evidence(tmp_path):
    write(tmp_path/'corrected_ds.json',{'seeds':[
        {'real_original_D_updates':2,'real_original_S_updates':64,'actual_T_updates':0,
         'D_weights_changed':True,'S_weights_changed':True} for _ in range(2)]})
    write(tmp_path/'original_74_audit.json',{'complete_original_74_integration':True})
    write(tmp_path/'nonempty_stress.json',{'total_native_unfinished':14,
        'trajectories':[{'native_unfinished':8},{'native_unfinished':6}]})
    r=summarize(tmp_path,{'tests':'success'})
    assert r['actual_native_ds_optimizer_smoke_pass']
    assert r['exact_nonempty_pressure_reference_executed']
    assert r['original_74T_optimizer_integration_pass']
    assert not r['new_7200s_continuous_DST_joint_training_pass']
    assert not r['promotion_allowed']
