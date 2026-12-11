"""Comparator regression only; fixtures do NOT represent real P9 source evidence."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
import json,pytest
from edge_joint.native7200.validation.compare_p9_tapes import compare, SOURCE_P9_COMMIT

def _tapes(tmp_path,field='end_s',alter=0):
    base=dict(kind='manifest',source_commit=SOURCE_P9_COMMIT,physics_sha256='a',
        traffic_sha256='b',policy_sha256='c',layout_sha256='d',seed=13)
    ev=dict(kind='request',sequence=0,uid=1004,arrival_gs=2,stage=3,
            route=[1,2,3],end_s=14400.331234,expired=False,active=[2,3])
    a=tmp_path/'src.jsonl';b=tmp_path/'dst.jsonl'
    a.write_text(json.dumps(base)+'\n'+json.dumps(ev)+'\n')
    other=dict(ev);other[field]=other[field]+alter if isinstance(other[field],float) else alter
    b.write_text(json.dumps(base)+'\n'+json.dumps(other)+'\n')
    return a,b

def test_p9_comparator_accepts_small_float_roundoff(tmp_path):
    a,b=_tapes(tmp_path,alter=1e-8)
    assert compare(a,b)['status']=='PASS'

def test_p9_comparator_fails_mismatched_physical_result(tmp_path):
    a,b=_tapes(tmp_path,alter=1e-3)
    with pytest.raises(AssertionError):compare(a,b)

def test_p9_comparator_rejects_missing_reference_record(tmp_path):
    a,b=_tapes(tmp_path)
    b.write_text(b.read_text().splitlines()[0]+'\n')
    with pytest.raises(AssertionError):compare(a,b)
