"""True original Python P9/V1 completed-request source parity, offline fixture.

Upstream source provenance and regeneration: GitHub Actions run 48554894538,
artifact 16409664166, original SHA256 in the fixture identity JSON.
Does NOT claim parity of every internal event or unseen input state.
"""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import hashlib,json,sys
from pathlib import Path
import pytest
ROOT=PROJECT
from edge_joint.native7200.native_paths import executable_path
from edge_joint.native7200.validation.replay_archived_p9_reference import replay
FIXTURE=FIXTURES/'p9_original_v1_normal20'

@pytest.mark.parametrize('arm',['A','B'])
def test_archived_original_python_p9_request_outcomes_match_cpp(arm,tmp_path):
    identity=json.loads((FIXTURE/'source_identity.json').read_text())
    assert identity['archive_sha256']=='adc1a73cd11d35dec7e6e2b5078d1f7e9aee6b6b085d6f72de7dcc384835d7e9'
    source=FIXTURE/'normal20'/arm/'raw_requests'/'period-0000.jsonl.gz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==identity['arms'][arm]['file_sha256']
    result=replay(FIXTURE,executable_path(),scenario='normal20',arm=arm,
        end=100.,abs_tol=1e-7,rel_tol=1e-8,output_path=tmp_path/f'{arm}.json')
    assert result['matched_request_records']>=2000
    assert result['status']=='PASS'
    assert result['difference_count']==0
    assert result['max_completion_time_error_seconds']<1e-9


def test_real_reference_is_not_assumed_to_be_array_sorted_by_request_id():
    import gzip
    file=FIXTURE/'normal20'/'A'/'raw_requests'/'period-0000.jsonl.gz'
    with gzip.open(file,'rt') as f:
        ids=[json.loads(row)['id'] for row in f]
    assert ids!=sorted(ids), 'Provenance fixture should preserve source archive arrival/file ordering'


def test_archived_reference_replay_rejects_modified_finish_time(tmp_path):
    import gzip, shutil
    fixture=tmp_path/'normal20'/'A'/'raw_requests'
    fixture.mkdir(parents=True)
    archive=FIXTURE/'normal20'/'A'/'raw_requests'/'period-0000.jsonl.gz'
    with gzip.open(archive,'rt') as f:
        lines=[json.loads(row) for row in f]
    lines[0]['finish']+=0.1
    with gzip.open(fixture/'period-0000.jsonl.gz','wt') as f:
        for row in lines:f.write(json.dumps(row)+'\n')
    with pytest.raises(RuntimeError,match='P9 source/native disagreement'):
        replay(tmp_path,executable_path(),scenario='normal20',arm='A',
            end=100.,abs_tol=1e-7,rel_tol=1e-8,output_path=tmp_path/'should_fail.json')
