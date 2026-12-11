"""Deployment-change trace at 7200s, without altering in-flight jobs."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import hashlib,json,struct,subprocess,sys
from pathlib import Path
ROOT=PROJECT
from edge_joint.native7200.native_paths import executable_path
INPUT=struct.Struct('<di4xqii')

def test_cli_trace_reports_actual_macro_deployment_boundary(tmp_path):
    inp=tmp_path/'requests.bin'
    inp.write_bytes(INPUT.pack(7199.92,0,13001,3,1)+INPUT.pack(7200.15,1,13002,10,3))
    sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
    manifest=tmp_path/'manifest.jsonl'
    manifest.write_text(json.dumps(dict(kind='manifest',source_commit='733dbbc77d8e392e33808456efd1ed0297ab64df',
      physics_sha256=sha(CONFIG_DIR/'physical_inputs.json'),traffic_sha256=sha(inp),
      policy_sha256='heuristic_frozen',layout_sha256='A_to_B_at_7200',seed=13),separators=(',',':'))+'\n')
    baseline=tmp_path/'base.bin';native=tmp_path/'with_trace.bin';trace=tmp_path/'events.jsonl'
    common=[str(executable_path()),'--in',str(inp),'--layout','A',
            '--switch','B','--end','7200.3']
    for output,extra in ((baseline,[]),(native,['--trace',str(trace),
                                                 '--trace-manifest',str(manifest)])):
        proc=subprocess.run(common+['--out',str(output)]+extra,capture_output=True,text=True)
        assert proc.returncode==0,(proc.stderr,proc.stdout)
    assert baseline.read_bytes()==native.read_bytes()
    rows=[json.loads(line) for line in trace.read_text().splitlines()[1:]]
    layout=[x for x in rows if x['kind']=='layout']
    assert len(layout)==1
    assert layout[0]['time_s']==7200
    assert len(layout[0]['mask'])==28*32
    assert all(ch in '01' for ch in layout[0]['mask'])
