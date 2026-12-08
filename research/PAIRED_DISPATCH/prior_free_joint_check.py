"""Exercise a real post-prefix joint D/S and T block with forbidden D guidance set to fail."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from edge_joint import matched_service as native, paired_runner as runner
from research.DST_5040 import deployment_improvement as physical
from research.D_LEARNED import credit
from research.DST_ZERO_FRONTIER.train import Experiment
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    folder=a.output.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    prepare()
    configure(folder)
    ckpt=torch.load(a.snapshot,map_location='cpu',weights_only=False)
    if ckpt['checkpoint_gs']!=64 or ckpt['state']['d_architecture']['kind']!='prior-free-matrix':
        raise ValueError('This smoke check requires a 64-GS prior-free evaluation snapshot')
    learner=native.Learners(ckpt['seed'],scales=ckpt['scales'])
    learner.restore(ckpt['state'])
    initial=learner.counts()
    previous=learner.hashes()
    experiment=Experiment('prior-free-matrix',folder/'snapshots',folder,set())
    def forbidden(*args,**kwargs):
        raise AssertionError('A removed D helper executed in the prior-free arm')
    # Exercise a joint block directly after restoration. The pilot snapshots omit old
    # S intervention samples, so this run is only a wiring/physics check, never a continuation result.
    with ExitStack() as stack:
        stack.enter_context(patch.object(physical,'ONLINE_PERIODS',(8,)))
        for owner,symbol in ((runner,'deployment_objective'),(physical,'online_deployment_update'),
                             (credit,'online_update'),(experiment,'refit_direct')):
            stack.enter_context(patch.object(owner,symbol,forbidden))
        periods,stopped,factual_aux=runner.timing_episode(learner,folder,folder,
            native.read('runs/results/EXP112/protocol.json')['candidate'],'paired',0,
            train_periods=8,online_improvements=True,experiment=experiment)
    final=learner.counts()
    if stopped or periods!=8 or final['D']-initial['D']!=1 or learner.hashes()['D']==previous['D']:
        raise AssertionError('Joint factual block failed to produce one real native D update')
    if (folder/'online_deployment.jsonl').exists():
        raise AssertionError('A removed D auxiliary wrote a training record')
    with (folder/'budget_boundary.json').open() as f:
        boundary=json.load(f)
    assert boundary['final_time']==4040 and boundary['frozen_physical_windows']==160
    with (folder/'pairs.0.jsonl').open() as f:
        pair_count=sum(1 for _ in f)
    result=dict(snapshot=a.snapshot.name,seed=learner.seed,initial=initial,final=final,
                joint_timing_windows=periods,native_ds_windows=8,matched_timing_pairs=pair_count,
                extra_timing_pair_physical_windows=factual_aux,
                frozen_settlement_windows=boundary['frozen_physical_windows'],forbidden_d_calls=0,
                original_D_hash=previous['D'],updated_D_hash=learner.hashes()['D'],
                preserved_timing=True,completed=True)
    (folder/'verification.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
