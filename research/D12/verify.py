"""Read-only checks of D12 checkpoints/actions, writing only the audit receipt."""
import argparse
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from agents.deployment.policy import JointPlacementPPO
from comparison.d09 import Physical,connect_continuous,full_state


def verify(folder,reader=None):
    torch.set_num_threads(1)
    manifest=json.loads((folder/'manifest.json').read_bytes())
    library=Path(manifest['library'])
    assert sha256(library.read_bytes()).hexdigest()==manifest['dll_sha256']
    if reader is not None:library=reader.resolve()
    lib=connect_continuous(C.CDLL(str(library)))
    checked=[]
    for file in sorted(folder.glob('action-*.npz'),key=lambda p:int(p.stem.split('-')[-1])):
        p=int(file.stem.split('-')[-1])
        checkpoint=folder/('initial.pt' if p==0 else f'boundary-{p}.pt')
        if not checkpoint.exists():continue
        saved=torch.load(checkpoint,weights_only=False)
        if p>=saved['horizon']:continue
        assert saved['period']==p and saved['current'] is None
        handle=lib.review_restore_training(os.fsencode(checkpoint.with_suffix('.chk')))
        assert handle
        sim=Physical(lib,handle)
        try:
            obs=full_state(sim,saved['source'],saved['ledger'],saved['old'],p,saved['horizon'])
            net=JointPlacementPPO();net.load_state_dict(saved['actor'])
            action=np.load(file)
            with torch.no_grad():
                x,trace,logp,_,value=net.action(obs,trace=action['trace'])
            np.testing.assert_array_equal(x,action['matrix'])
            checked.append(dict(period=p,trace_tokens=len(trace),logp=float(logp),value=float(value),
                matrix_sha=sha256(x.tobytes()).hexdigest(),checkpoint_sha=sha256(checkpoint.read_bytes()).hexdigest()))
        finally:sim.close()
    path=folder/'summary.json'
    result=json.loads(path.read_bytes()) if path.exists() else {}
    return dict(folder=str(folder),execution_sha=manifest['sha'],actions=checked,
                reader_library=str(library),reader_sha256=sha256(library.read_bytes()).hexdigest(),
                status=result.get('status','running'),updates=result.get('updates'),
                original_return=result.get('original_return'),mean_ms=result.get('mean_ms'),
                files={p.name:sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
                       if p.suffix=='.json'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--library',type=Path,help='Compatible D12 reader-bound correction build')
    args=parser.parse_args()
    report=[verify(folder,args.library) for folder in args.folders]
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps([dict(folder=r['folder'],verified_actions=len(r['actions']),status=r['status']) for r in report]))
