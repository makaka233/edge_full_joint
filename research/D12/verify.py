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
from simulation.reward import system_reward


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
            generator=torch.Generator();generator.set_state(saved['generator'])
            with torch.no_grad():
                x,trace,logp,_,value=net.action(obs,trace=action['trace'])
                drawn,drawn_trace,drawn_logp,_,_=net.action(obs,generator)
            np.testing.assert_array_equal(x,action['matrix'])
            np.testing.assert_array_equal(drawn,action['matrix'])
            np.testing.assert_array_equal(drawn_trace,action['trace'])
            torch.testing.assert_close(logp,drawn_logp,rtol=0,atol=0)
            checked.append(dict(period=p,trace_tokens=len(trace),logp=float(logp),value=float(value),
                saved_rng_replay=True,
                matrix_sha=sha256(x.tobytes()).hexdigest(),checkpoint_sha=sha256(checkpoint.read_bytes()).hexdigest()))
        finally:sim.close()
    path=folder/'summary.json'
    result=json.loads(path.read_bytes()) if path.exists() else {}
    interruption=folder/'interruption.json'
    if not result and interruption.exists():
        result=json.loads(interruption.read_bytes())
    accounting={}
    if result.get('checkpoint'):
        final=Path(result['checkpoint']);saved=torch.load(final,weights_only=False)
        h=lib.review_restore_training(os.fsencode(final.with_suffix('.chk')));assert h
        sim=Physical(lib,h)
        try:
            stat=sim.stat()[0]
            assert sim.now==result['time_s']
            accounting=dict(pending=int(stat[1]),peak=int(stat[2]),physical_s=sim.now,
                max_capacity_error=float(stat[4]),max_time_error=float(stat[5]),work_error=float(stat[8]))
            if result['status']=='settled':
                age=sim.ages(saved['horizon']);assert not age[:,1].any()
                rewards=[float(system_reward(a[2]/a[0] if a[0] else 0.,c)) for a,c in zip(age,saved['costs'])]
                weighted=sum(.99**p*r for p,r in enumerate(rewards))
                redistributed=sum(.99**r['period']*r['reward_increment'] for r in saved['rows'])
                assert np.isclose(weighted,redistributed,rtol=1e-9,atol=1e-8)
                assert np.isclose(sum(rewards),result['original_return'])
                assert np.isclose(1000*age[:,2].sum()/age[:,0].sum(),result['mean_ms'])
                accounting.update(raw_rewards=rewards,discounted_reward=weighted,
                    redistribution_error=redistributed-weighted,cohorts=age.tolist())
        finally:sim.close()
    return dict(folder=str(folder),execution_sha=manifest['sha'],actions=checked,
                reader_library=str(library),reader_sha256=sha256(library.read_bytes()).hexdigest(),
                accounting=accounting,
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
