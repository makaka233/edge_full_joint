"""A forged JSON receipt must never authorize a verified GitHub release."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import json
import pytest
from pathlib import Path
from edge_joint.native7200.validation.compare_p9_tapes import compare, SOURCE_P9_COMMIT
from edge_joint.native7200.validation.acceptance_source_integrity import verify

def tape(tmp_path,number=1010):
    x=tmp_path/'source.jsonl'; y=tmp_path/'native.jsonl'
    manifest=dict(kind='manifest',source_commit=SOURCE_P9_COMMIT,physics_sha256='q',
                  traffic_sha256='r',policy_sha256='s',layout_sha256='t',seed=13)
    events=[dict(kind='event',sequence=i,uid=2**32+i,time_s=i/100,
                 resource=3,remaining=0.8,active=True) for i in range(number)]
    body='\n'.join(json.dumps(v) for v in [manifest]+events)+'\n'
    x.write_text(body);y.write_text(body)
    receipt=compare(x,y,minimum_records=1000)
    receipt['case']='normal_low'
    path=tmp_path/'normal_low.json';path.write_text(json.dumps(receipt))
    return x,y,path

def test_real_reverification_reads_both_physical_tapes(tmp_path):
    _,_,receipt=tape(tmp_path)
    assert verify('normal_low',receipt,require_source_provenance=False)['comparison_records']==1010

def test_forged_receipt_with_no_files_rejected(tmp_path):
    _,_,receipt=tape(tmp_path)
    r=json.loads(receipt.read_text());r['source_trace_path']=str(tmp_path/'not_there.jsonl')
    receipt.write_text(json.dumps(r))
    with pytest.raises((OSError,ValueError)):verify('normal_low',receipt,require_source_provenance=False)

def test_mutated_source_event_rejected_despite_pass_receipt(tmp_path):
    src,_,receipt=tape(tmp_path)
    src.write_text(src.read_text().replace('"remaining": 0.8','"remaining": 0.9',1))
    with pytest.raises(ValueError):verify('normal_low',receipt,require_source_provenance=False)

def test_receipt_for_another_scenario_rejected(tmp_path):
    _,_,receipt=tape(tmp_path)
    with pytest.raises(ValueError):verify('learned_S',receipt,require_source_provenance=False)

def test_identical_path_is_not_independent_source(tmp_path):
    src,_,receipt=tape(tmp_path)
    r=json.loads(receipt.read_text());r['candidate_trace_path']=str(src)
    receipt.write_text(json.dumps(r))
    with pytest.raises(ValueError):verify('normal_low',receipt,require_source_provenance=False)


def test_source_provenance_is_mandatory_for_release(tmp_path):
    _,_,receipt=tape(tmp_path)
    with pytest.raises(OSError):verify('normal_low',receipt)
