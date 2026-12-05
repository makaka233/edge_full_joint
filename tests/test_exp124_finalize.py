"""Finalization cannot turn missing physical evidence into a successful run."""
import json
from pathlib import Path
import pytest

from scripts.exp124_finalize import build,paired_result,FIELDS


def test_incomplete_report_is_truthful_and_runs_no_physics(tmp_path):
    root=tmp_path/'results';doc=tmp_path/'research';root.mkdir()
    protocol=dict(hard_cap_gs=3800,jobs={'train.C.123':dict(mode='train',seed=123,arm='C',steps=336)})
    (root/'protocol.json').write_text(json.dumps(protocol),encoding='utf8')
    z=build(root,doc,plots=False,verify_protection=False,manifest=False)
    assert not z['complete'] and z['missing']==['train.C.123']
    assert z['new_physics_from_report']==z['new_gradients_from_report']==0
    assert not z['directional_support']['new_D']['paired_reward_and_E2E_positive']
    assert '尚未完整完成' in (doc/'AUTO_RESULTS.md').read_text(encoding='utf8')
    assert not (root/'physical_budget.json').exists()


def test_paired_results_require_identity_and_horizon():
    trace=[[0,1,0.,2,3]]
    a=dict(request_identity='same',request_trace=trace,scored_periods=[1],metrics={k:1. for k in FIELDS})
    b=dict(a,metrics={k:2. for k in FIELDS})
    z=paired_result(a,b,'B','C');assert z['delta']['reward']==1.
    with pytest.raises(AssertionError,match='stream'):paired_result(a,dict(b,request_trace=[[0,1,0.,2,4]]),'B','C')
    with pytest.raises(AssertionError,match='horizon'):paired_result(a,dict(b,scored_periods=[2]),'B','C')


def test_failure_records_are_not_deleted_or_hidden(tmp_path):
    root=tmp_path/'results';root.mkdir()
    (root/'protocol.json').write_text(json.dumps(dict(hard_cap_gs=3800,jobs={'train.A.3':dict(mode='train',seed=3)})))
    failure={'job':'train.A.3','error':'deliberate fixture failure'}
    (root/'failures.jsonl').write_text(json.dumps(failure)+'\n')
    z=build(root,tmp_path/'doc',plots=False,verify_protection=False,manifest=False)
    assert z['failures']==[failure] and not z['complete']
    assert json.loads((root/'failures.jsonl').read_text())==failure
