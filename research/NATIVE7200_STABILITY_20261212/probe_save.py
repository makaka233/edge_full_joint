"""Offline isolation only. Neither variant writes a checkpoint or runs physics."""
import argparse
import json
import os
from pathlib import Path

import torch
from edge_joint.native7200.validation.compare_resume import checked_manifest
from edge_joint.native7200.validation.profile_stability import Meter
from edge_joint.native7200.training_checkpoint import code_identity


class Discard:
    def __init__(self):
        self.size=0

    def write(self,data):
        n=memoryview(data).nbytes
        self.size+=n
        return n

    def flush(self):
        pass


def measure(cp, variant):
    torch.set_num_threads(1)
    manifest=checked_manifest(cp)
    if manifest['code_sha256']!=code_identity() or manifest['seed']!=13 or manifest['next_period']!=8:
        raise ValueError('Use the trusted 13a GS 8 checkpoint on the exact source build')
    state=torch.load(cp/'learner.pt',map_location='cpu',weights_only=False)
    s=state['s']
    if len(s.data)!=32768:
        raise ValueError('Expected a full replay')
    # Keep the same full replay alive in both arms. Only change the view passed
    # to the serializer. No partial state can be persisted or loaded.
    shadow=type(s).__new__(type(s))
    shadow.__dict__=s.__dict__.copy()
    if variant=='exclude':
        shadow.data=[]
    counter=Discard()
    meter=Meter()
    before=meter.memory()
    start=meter.stamp()
    torch.save(dict(state,s=shadow),counter)
    duration=meter.elapsed(start)
    after=meter.memory()
    return dict(variant=variant,source=manifest['files']['learner.pt'],pid=os.getpid(),
                replay_retained=len(s.data),replay_serialized=len(shadow.data),
                discarded_bytes=counter.size,before=before,after=after,**duration)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path,help='Trusted local 13a GS 8 checkpoint')
    p.add_argument('variant',choices=['full','exclude'])
    args=p.parse_args()
    print(json.dumps(measure(args.checkpoint,args.variant)))
