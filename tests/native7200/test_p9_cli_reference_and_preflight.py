"""Physical-C++ CLI boundary vs production library, and cgroup-aware preflight."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
import json,re,struct,subprocess,sys
import numpy as np

ROOT=PROJECT
from edge_joint.native7200.native_bridge import Runner
from edge_joint.native7200.native_paths import executable_path
from edge_joint.native7200 import preflight_official


def test_official_preflight_uses_actual_cgroup_quota(monkeypatch,tmp_path):
    monkeypatch.setattr(preflight_official, 'WINDOWS', False)
    monkeypatch.setattr(preflight_official,'host_memory_total',lambda: 12*(1<<30))
    monkeypatch.setattr(preflight_official,'cgroup_mem_limit',lambda: 4*(1<<30))
    result=preflight_official.check(tmp_path,min_memory_gib=8,min_disk_gib=0)
    assert result['status']=='NOT_READY'
    assert result['memory_gib']==4
    assert result['host_memory_gib']==12
    assert result['cgroup_memory_limit_gib']==4
    assert any('Memory 4.0' in x for x in result['failures'])


def test_cli_switch_does_not_rewind_first_post_boundary_event(tmp_path):
    native=executable_path()
    if not native.exists():raise RuntimeError('Build native CLI before physical parity tests')
    assert struct.calcsize('<di4xqii')==32
    text=(NATIVE/'scenario.hpp').read_text()
    match=re.search(r'constexpr int B_HOSTS\[10\] = \{([^}]*)\}',text)
    assert match
    hosts=[int(x.strip()) for x in match.group(1).split(',')]
    assert len(hosts)==10
    layout=np.zeros((28,32),dtype=bool)
    layout[:,hosts]=True
    rows=[dict(id=i,user=30000+i,arrival=at,access=ap,service=service)
          for i,(at,ap,service) in enumerate([
              (7199.72,3,5),(7199.81,7,2),(7199.90,12,9),
              (7199.98,19,4),(7200.01,2,7),(7200.08,1,0),
              (7200.15,16,6),(7200.20,25,8)])]
    trace={}
    def terminal(rid,t,failed):
        assert rid not in trace
        trace[rid]=(float(t),int(failed))
    r=Runner('A',done=terminal)
    try:
        r.arrivals([x for x in rows if x['arrival']<7200.])
        r.advance(7200.)
        r.set_layout(layout)
        r.arrivals([x for x in rows if x['arrival']>=7200.])
        r.advance(7202.0)
        assert r.verify()['code']==0
        assert len(trace)==len(rows)
    finally:r.close()
    source=tmp_path/'arrival.bin';output=tmp_path/'out.bin'
    with open(source,'wb') as fp:
        for item in rows:
            fp.write(struct.pack('<di4xqii',item['arrival'],item['id'],item['user'],item['access'],item['service']))
    p=subprocess.run([str(native),'--in',str(source),'--out',str(output),
        '--layout','A','--switch','B','--end','7200.5'],text=True,capture_output=True)
    assert p.returncode==0,(p.stdout,p.stderr)
    measurements={}
    with open(output,'rb') as f:
        while rec:=f.read(13):
            assert len(rec)==13
            rid,status,finish=struct.unpack('<iBd',rec)
            measurements[rid]=(finish,int(status==3))
    assert trace.keys()==measurements.keys()
    for rid in trace:
        a,b=trace[rid],measurements[rid]
        assert a[1]==b[1]
        assert abs(a[0]-b[0])<1e-9,(rid,a,b)
