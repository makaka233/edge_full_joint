"""Compare in-memory serialization; both cases discard their complete output."""
import argparse
import json
import time
import torch
from edge_joint.native7200.paths import RESULTS
from edge_joint.native7200.training_checkpoint import save_learner
from edge_joint.native7200.validation.compare_resume import checked_manifest
from edge_joint.native7200.validation.profile_stability import Meter
from research.NATIVE7200_STABILITY_20261212.probe_save import Discard


def measure(kind):
    torch.set_num_threads(1)
    path=RESULTS/'NATIVE7200_STABILITY_20261212/paired/13a/seed13_checkpoints/gs00008'
    manifest=checked_manifest(path)
    state=torch.load(path/'learner.pt',map_location='cpu',weights_only=False)
    assert len(state['s'].data)==32768
    save=torch.save if kind=='baseline' else save_learner
    sink=Discard()
    meter=Meter()
    before=meter.memory()
    start=time.perf_counter()
    save(state,sink)
    print(json.dumps(dict(kind=kind,elapsed=time.perf_counter()-start,bytes=sink.size,
                          sha256=manifest['files']['learner.pt'],before=before,after=meter.memory())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['baseline','candidate'])
    measure(p.parse_args().kind)
