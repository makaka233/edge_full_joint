"""Replay the interrupted 176-GS physical pilot and verify its preserved prefix and terminal."""
import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch

from edge_joint import paired_runner
from research.DST_ZERO_FRONTIER.train import train
from .prior_free_joint176 import SEEDS,equivalent,read,store


def recover(root,seed):
    destination=root/'retry'
    state={}
    standard=paired_runner.finish_budget_trajectory
    def release_finished_stages(learner,env,sim,*args,**kwargs):
        # This cleanup occurs after the last factual gradient/observation and before the
        # unchanged frozen suffix. Simulator transition records have already been admitted
        # to the learner's FIFO. Neither queues nor learner replay/weights are changed.
        state['retired_simulator_transition_records']=len(sim.transitions)
        state['learner_fifo_size']=len(learner.sreplay)
        state['physical_time']=sim.now
        sim.transitions.clear()
        gc.collect()
        return standard(learner,env,sim,*args,**kwargs)
    with patch.object(paired_runner,'finish_budget_trajectory',release_finished_stages):
        train(argparse.Namespace(root=destination,seed=seed,arm='prior-free-matrix',
              windows=176,scheduler='cold-outcome-ranker',snapshots=[0,32,64,112,176],
              continue_from=None,initial_active_probability=.5))
    verify(root,seed,state)


def verify(root,seed,cleanup):
    import json
    retry=root/'retry'
    first=root/'training/workers/paired'/str(seed)
    second=retry/'training/workers/paired'/str(seed)
    finish=read(second/'finished.json')
    boundary=read(second/'budget_boundary.json')
    assert finish['checkpoint_gs']==176 and not finish['stopped'] and boundary['final_time']==4040
    assert boundary['frozen_physical_windows']==96 and boundary['final_training_cohort_settled']
    checkpoints={}
    for gs in (0,32,64,112,176):
        paths=[d/'snapshots'/str(seed)/f'{gs}.pt' for d in (root,retry)]
        a,b=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
        fields=('d','s','t','gate','dopt','gopt','sreplay','drng','srng','offset','hashes','s_actions','steps','d_updates','value_updates','episodes')
        for name in fields:
            assert equivalent(a['state'][name],b['state'][name]),(gs,name)
        assert equivalent(a['original_counts'],b['original_counts']) and equivalent(a['scales'],b['scales'])
        checkpoints[gs]=dict(hashes=a['state']['hashes'],counts=a['original_counts'])
    recovered={}
    for name in ('native.jsonl','timing.0.jsonl','post_budget.0.jsonl'):
        a=[json.loads(x) for x in (first/name).read_text().splitlines()]
        b=[json.loads(x) for x in (second/name).read_text().splitlines()]
        assert a and len(a)<=len(b)
        assert all(x==y for x,y in zip(a,b)),name
        recovered[name]=dict(original=len(a),repeated=len(b),identical_physical_prefix=True)
    assert len((second/'timing.0.jsonl').read_text().splitlines())==72
    assert len((second/'post_budget.0.jsonl').read_text().splitlines())==96
    store(root/f'recovery_{seed}.json',dict(original_exit_code=read(root/f'train_{seed}_process.json')['exit_code'],
          complete_repeat=True,seed=seed,checkpoints=checkpoints,matched=recovered,cleanup=cleanup,finished=finish,boundary=boundary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=SEEDS)
    a=p.parse_args()
    recover(a.root.resolve(),a.seed)
