"""Native P9 trace works with learned 24-feature S, not only heuristic CLI.

This is a functional trace contract. Source-P9 event equivalence requires
running the original Python hook on a separate genuine reference checkout.
"""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
import gzip,hashlib,json,sys
import numpy as np
ROOT=PROJECT
from edge_joint.native7200.native_bridge import Runner
from edge_s.native7200 import StrictS


def test_learned_s_native_event_trace_does_not_change_physical_outcome(tmp_path):
    archive=FIXTURES/'p9_original_v1_normal20/normal20/A/raw_requests/period-0000.jsonl.gz'
    with gzip.open(archive,'rt') as f:
        inputs=[json.loads(line) for line in f]
    arrivals=[dict(arrival=r['arrival'],id=r['id'],user=r['user'],access=r['access'],service=r['service'])
              for r in inputs if r['arrival']<1.5]
    arrivals.sort(key=lambda row:row['id'])
    assert len(arrivals)>20
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    manifest=dict(kind='manifest',source_commit='733dbbc77d8e392e33808456efd1ed0297ab64df',
      physics_sha256=sha(CONFIG_DIR/'physical_inputs.json'),traffic_sha256=sha(archive),
      policy_sha256='frozen_original_s_policy_seed13',layout_sha256=sha(NATIVE/'scenario.hpp'),seed=13)
    manifest_path=tmp_path/'manifest.jsonl'
    manifest_path.write_text(json.dumps(manifest,separators=(',',':'))+'\n')
    net=StrictS(13)
    def sim(record):
        r=Runner('A')
        try:
            r.set_native_s24(net.online,epsilon=0.,seed=1311,resource_q_prior=True)
            if record:r.enable_event_trace(tmp_path/'learned_S_cpp.jsonl',manifest_path,limit=10000)
            r.arrivals(arrivals);r.advance(3.1)
            if record:r.flush_event_trace()
            return r.statistics(),r.macro_detail(0),r.verify(),r.counters()
        finally:r.close()
    ref=sim(False);candidate=sim(True)
    assert ref[:3]==candidate[:3]
    assert np.array_equal(ref[3],candidate[3])
    rows=[json.loads(s) for s in (tmp_path/'learned_S_cpp.jsonl').read_text().splitlines()]
    assert rows[0]['kind']=='manifest'
    assert len(rows)>200
    assert {'dispatch','kkt','arrival','stage_finish'}<=set(r['kind'] for r in rows[1:])
    assert [r['sequence'] for r in rows[1:]]==list(range(len(rows)-1))
