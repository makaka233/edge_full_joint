"""Diagnostics-only event trace is deterministic, cannot change physical results.

Two C++ runs are only a *self-consistency* control. This does NOT certify the
seven source Python-vs-C++ physical cases: source provenance is deliberately
required separately by the strict release gate.
"""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
import gzip,hashlib,json,subprocess,sys
import pytest

ROOT=PROJECT
from edge_joint.native7200.native_paths import executable_path
from edge_joint.native7200.validation.replay_archived_p9_reference import STRUCT
from edge_joint.native7200.validation.compare_p9_tapes import compare, SOURCE_P9_COMMIT
from edge_joint.native7200.validation.acceptance_source_integrity import verify


def test_native_p9_trace_self_consistency_and_no_perturbation(tmp_path):
    archive=FIXTURES/'p9_original_v1_normal20/normal20/A/raw_requests/period-0000.jsonl.gz'
    with gzip.open(archive,'rt') as fd:
        rows=[json.loads(line) for line in fd]
    rows=[row for row in rows if row['arrival']<6.0]
    rows.sort(key=lambda x:x['id'])
    assert len(rows)>100 and [x['id'] for x in rows]==list(range(len(rows)))
    source=tmp_path/'inputs.bin'
    with source.open('wb') as fd:
        for r in rows:
            fd.write(STRUCT.pack(r['arrival'],r['id'],r['user'],r['access'],r['service']))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(kind='manifest',source_commit=SOURCE_P9_COMMIT,
        physics_sha256=sha(CONFIG_DIR/'physical_inputs.json'),traffic_sha256=sha(source),
        policy_sha256=sha(FIXTURES/'source_reference/agents.py'),
        layout_sha256=sha(NATIVE/'scenario.hpp'),seed=13)
    mp=tmp_path/'manifest.jsonl';mp.write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    traces=[];outputs=[]
    for i in range(2):
        trace=tmp_path/f'events_{i}.jsonl'; output=tmp_path/f'result_{i}.bin'
        cmd=[str(executable_path()),'--in',str(source),'--out',str(output),
             '--layout','A','--end','4.5','--trace',str(trace),
             '--trace-manifest',str(mp),'--trace-limit','10000']
        run=subprocess.run(cmd,capture_output=True,text=True)
        assert run.returncode==0,run.stderr[-1000:]
        traces.append(trace);outputs.append(output)
    baseline=tmp_path/'result_untraced.bin'
    cmd=[str(executable_path()),'--in',str(source),'--out',str(baseline),
         '--layout','A','--end','4.5']
    run=subprocess.run(cmd,capture_output=True,text=True)
    assert run.returncode==0,run.stderr[-1000:]
    assert sha(outputs[0])==sha(outputs[1])==sha(baseline)
    receipt=compare(*traces,minimum_records=1000)
    assert receipt['comparison_records']>3000
    assert {'kkt','arrival','dispatch','stage_finish'}<=set(receipt['counts'])
    # This is only C++-vs-C++; Git provenance must reject it as source P9.
    receipt['case']='normal_low';path=tmp_path/'normal_low.json'
    path.write_text(json.dumps(receipt))
    with pytest.raises(OSError):verify('normal_low',path)


def test_original_p9_trace_hook_compiles():
    import ast
    src=(PACKAGE/'validation/p9_original_trace_hook.py').read_text()
    ast.parse(src)
    assert 'CancellablePeriodSimulator' in src
