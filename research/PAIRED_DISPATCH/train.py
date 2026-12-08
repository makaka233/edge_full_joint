"""Train a continuous-queue, paired action-value scheduler with native D and T."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.paired_runner import timing_episode
from edge_joint.system_timing import configure_system_timing
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LEARNED.joint import enable_outcome
from scripts import exp088_run as physics
from scripts.joint_compare_frozen import file_hash
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure

from .scheduler import install


class Study(Experiment):
    def snapshot(self, learner, gs):
        if gs not in self.endpoints:
            return
        path=self.folder/f'{gs}.pt'
        if path.exists():
            raise FileExistsError(path)
        state=learner.state(include_scheduler_replay=False)
        if 'paired_dispatch' not in state['s']:
            raise RuntimeError('Paired scheduler was not included in checkpoint')
        publish(path,dict(kind='paired_dispatch_policy',seed=learner.seed,checkpoint_gs=gs,
                          state=state,scales=learner.t.scales,original_counts=learner.counts()))
        native.write(path.with_suffix('.json'),dict(seed=learner.seed,gs=gs,hashes=learner.hashes(),
                     counts=learner.counts(),checkpoint_sha256=file_hash(path)))
        print('snapshot',learner.seed,gs,flush=True)


def restore_evaluation(path,native_checkpoint=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['kind']=='frozen_snapshot':
        from research.D_LEARNED.evaluate import restored
        return restored(path)[0]
    if state['kind']!='paired_dispatch_policy' or 'paired_dispatch' not in state['state']['s']:
        raise ValueError('Unrecognized paired policy')
    learner=native.Learners(state['seed'],scales=state['scales'])
    enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
    install(learner)
    learner.restore(state['state'])
    return learner


@contextmanager
def record_dispatch_pairs(learner,folder,cycle):
    original=physics.step
    def step(env,sim,ctx,p,c,model,prepared,action,finalize=False,*,external_collection=None):
        if external_collection is None:
            return original(env,sim,ctx,p,c,model,prepared,action,finalize=finalize)
        if model[2] is not learner.s:
            raise RuntimeError('Main training simulator is using a different dispatch policy')
        with learner.s.capture(sim,c['id'],p) as audit:
            result=original(env,sim,ctx,p,c,model,prepared,action,finalize=finalize,
                            external_collection=external_collection)
        append(folder/'dispatch_pairs.jsonl',[dict(audit,case=c['id'],period=p,cycle=cycle,
               training_gs=learner.steps+cycle*168+p)])
        return result
    with patch.object(physics,'step',step):
        yield


def train(root,seed,budget):
    if budget<368 or (budget-368)%16:
        raise ValueError('The first complete joint cycle is 368 GS; add complete blocks of 16 GS')
    root=root.resolve()
    folder=root/'candidate'/str(seed)
    prefix=folder/'prefix64.pt'
    if not prefix.is_file():
        subprocess.run([sys.executable,'-m','research.PAIRED_DISPATCH.prefix','--root',str(root),'--seed',str(seed)],check=True)
    prepare()
    with run_lock(folder):
        if (folder/'paired_started.json').exists() or (folder/'updates.jsonl').exists():
            raise FileExistsError('Use a fresh root for a new pilot')
        configure(folder)
        saved=torch.load(prefix,map_location='cpu',weights_only=False)
        if (saved['seed'],saved['checkpoint_gs'])!=(seed,64):
            raise ValueError('Invalid common prefix')
        learner=native.Learners(seed,scales=saved['scales'])
        learner.restore(saved['state'])
        del saved
        protected=learner.hashes()
        install(learner)
        if learner.hashes()!=protected:
            raise ValueError('Installing the paired scheduler changed the shared warmup weights')
        spec=native.read('runs/results/EXP112/protocol.json')['candidate']
        exp=Study('direct-matrix',folder/'snapshots',folder,{96,176,368,704,budget})
        native.write(folder/'paired_started.json',dict(seed=seed,gs=64,hashes=protected,counts=learner.counts()))
        gs,cycle,stopped=64,0,False
        while gs<budget and not stopped:
            if cycle==1:
                configure_system_timing(learner.t,'risk',learner.t.system_credit['delay_weight'],bounded_queue=True)
            periods=168 if cycle==0 else min(168,(budget-gs)//2)
            with record_dispatch_pairs(learner,folder,cycle):
                actual,stopped,extra=timing_episode(learner,root/'training',folder,spec,'paired',cycle,
                    shadow_periods=32 if cycle==0 else 0,train_periods=periods,online_improvements=True,experiment=exp)
            gs=learner.steps+168*cycle+actual
            append(folder/'cycles.jsonl',[dict(cycle=cycle,gs=gs,periods=actual,timing_pair_windows=extra,stopped=stopped)])
            if not stopped and actual==168:
                publish(folder/'last.pt',dict(kind='paired_dispatch_training',seed=seed,checkpoint_gs=gs,
                    cycle=cycle,scales=learner.t.scales,state=learner.state()))
            cycle+=1
        if not stopped and gs!=budget:
            raise RuntimeError('Unexpected number of main physical windows')
        native.write(folder/'finished.json',dict(seed=seed,gs=gs,stopped=stopped,counts=learner.counts(),hashes=learner.hashes()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--windows',type=int,default=704)
    args=parser.parse_args()
    train(args.root,args.seed,args.windows)
