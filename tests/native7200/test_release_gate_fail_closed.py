"""Negative release-gate controls: no real P9/168+336 evidence -> never PASS."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import json
from edge_joint.native7200.validation.release_gate import SOURCE_BLOBS, verify_blob, check

def test_release_gate_source_git_blobs_intact():
    assert all(verify_blob(k,v) for k,v in SOURCE_BLOBS.items())

def test_release_gate_rejects_missing_original_p9_and_official_full_runs(tmp_path):
    log=tmp_path/'unit.log';log.write_text('46 passed in 99.9s\n')
    result=check(log,tmp_path/'missing168',tmp_path/'missing336',tmp_path/'missing_p9')
    assert result['status']=='BLOCKED'
    assert result['verified_branch_allowed'] is False
    assert len(result['blockers'])>=8

def test_release_gate_fails_on_unsubstantiated_p9_receipt(tmp_path):
    log=tmp_path/'unit.log';log.write_text('46 passed in 99.9s\n')
    p9=tmp_path/'p9';p9.mkdir()
    (p9/'normal_low.json').write_text(json.dumps({'status':'PASS','source_commit':'wrong',
             'comparison_records':10000000,'source_trace_sha256':'fiction',
             'candidate_trace_sha256':'fiction','identity':{'seed':13}}))
    result=check(log,tmp_path/'missing168',tmp_path/'missing336',p9)
    assert result['status']=='BLOCKED'
    assert result['checks']['original_P9_physics_normal_low'] is False
