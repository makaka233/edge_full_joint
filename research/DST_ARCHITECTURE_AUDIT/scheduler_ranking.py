"""Count how often the learned dispatch term changes greedy choices on stored training replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_s.agent import resource_advantage
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare


@torch.no_grad()
def evaluate(path):
    model, identity = load_policy(dict(kind='checkpoint',path=str(path),sha256=file_hash(path)))
    data = model.sreplay.data
    if not data or not model.s.resource_q_prior:
        raise ValueError('Expected a nonempty 24-feature resource-prior checkpoint')
    indices = np.linspace(0,len(data)-1,min(len(data),8192),dtype=int)
    counts = dict(residual_overrides=0,quarter_overrides=0,quarter_vs_full=0,
                  states=0, multiple_legal=0)
    for start in range(0,len(indices),128):
        rows = [data[i] for i in indices[start:start+128]]
        x = torch.as_tensor(np.stack([row.obs for row in rows]))
        mask = x[...,7] > .5
        prior = resource_advantage(x,model.s.config.latency_ref_seconds)
        learned = OriginalS.team_q(model.s,x)
        combined = model.s.team_q(x)
        if not torch.allclose(prior+learned,combined,rtol=0,atol=1e-6):
            raise ValueError('Native active Q score did not match its decomposition')
        def action(score):
            return score.masked_fill(~mask,-1e9).argmax(-1)
        a, b, c = action(prior), action(combined), action(prior+.25*learned)
        counts['states'] += len(rows)
        counts['multiple_legal'] += int((mask.sum(-1)>1).sum())
        counts['residual_overrides'] += int((a!=b).sum())
        counts['quarter_overrides'] += int((a!=c).sum())
        counts['quarter_vs_full'] += int((b!=c).sum())
    return dict(seed=identity['seed'],training_gs=identity['training_gs'],replay_size=len(data),
                **counts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoints', type=Path,nargs='+',required=True)
    cli.add_argument('--output', type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    prepare()
    native.install('multi')
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump([evaluate(p) for p in args.checkpoints],stream,indent=2)
