"""One matched parameterization experiment. Only sealed on-policy cold actions."""
import csv
from hashlib import sha256
import json
import time

import numpy as np
import torch

from edge_d.density_head import DensityHead
from edge_d.row_policy import RowPolicy
from .environment_b import dump, table
from .environment_b_design import resources
from .environment_b_pair import require
from .urban_graph_audit import fingerprint
from .urban_step_review import components
from .urban_value import DRAWS, ROOT as OLD, SEEDS, TRAIN, proposal
from .urban_value_step import (assert_equal, fresh, loss_and_direction, replay_proposal,
                               snapshot, update)


def candidate(seed, state):
    base, _, scale = fresh(seed, state)
    model = RowPolicy(base, state).eval()
    return model, torch.optim.Adam(model.parameters(), lr=3e-4), scale


def paired_inputs(seed, init, state, head, archive):
    """Execute the original exact solver once per training draw and verify the actual label."""
    model = init[0]
    with torch.no_grad():
        scores = model.scores(state).double()
    actions, rewards, log = [], [], []
    for index, key in enumerate(DRAWS):
        name = f's{seed}_d{index}'
        row = archive[name]
        folder = OLD/'trial'/str(TRAIN[index//2][2])
        a = proposal(init,scores,head,key)
        native = json.loads((folder/f'{name}.jsonl').read_bytes())
        verified = json.loads((folder/'verified.json').read_bytes())
        actual = json.loads((folder/'plans.json').read_bytes())[name]
        arm = verified['arms'][name]
        reward = native['reward_raw']
        require(row['draw']==str(key) and row['demand']==folder.name
                and row['model']==fingerprint(model)
                and row['mean_sha256']==sha256(a.mean.numpy()).hexdigest()
                and row['latent_sha256']==sha256(a.latent.numpy()).hexdigest()
                and row['matrix_sha256']==sha256(a.solution.matrix).hexdigest()==arm['layout_sha256']
                and actual==[np.packbits(a.solution.matrix).tobytes().hex()]
                and a.solution.objective==int(row['objective'])
                and float(row['log_density'])==a.log_density.item()
                and verified['status']=='PASS' and verified['request_sha256']==row['request_sha256']
                and float(row['reward'])==reward and abs(arm['reward']-reward)<1e-7,
                'Off-policy or incomplete archive '+name)
        actions.append(a)
        rewards.append(reward)
        log.append(dict(arm=name, key=key, request=row['request_sha256'], latent=row['latent_sha256'],
                        matrix=row['matrix_sha256'], objective=a.solution.objective,
                        seconds=a.solution.seconds, reward=reward, baseline_index=index^1))
    return scores, actions, rewards, log


def one(learner, state, initial, samples, rewards):
    model,_,scale = learner
    scores = model.scores(state).double()
    require(torch.equal(initial,scores.detach()), 'Different initial scores')
    copies = [replay_proposal(scores,scale,k,a) for a,k in zip(samples,DRAWS,strict=True)]
    _, h, _ = loss_and_direction(copies,rewards)
    start = time.perf_counter()
    stats = update(learner,scores,copies,rewards)
    seconds = time.perf_counter()-start
    with torch.no_grad():
        shift = model.scores(state).double()-initial
    residual = shift-shift.mean(1,keepdim=True)
    info = components(shift.numpy())
    info.update(within_stage_rms=float(residual.square().mean().sqrt()),
                gradient_inner_position=float((h*residual).sum()),
                gradient_inner_total=float((h*shift).sum()),
                latent_kl=float(shift.square().sum()/(2*.5**2)),
                max_row_shift=float(shift.mean(1).abs().max()))
    if isinstance(model,RowPolicy):
        require(float(model.b.detach().abs().max())<=.00030001 and
                torch.allclose(shift.mean(1),model.b.detach(),atol=1e-12,rtol=0),
                'Row displacement escaped the count coordinates')
    return stats, info, seconds


def fit(out, frozen, hw, state, commit):
    with (OLD/'trial/train.csv').open(encoding='utf8',newline='') as f:
        archive = {row['arm']:row for row in csv.DictReader(f)}
    require(len(archive)==16, 'Invalid paired budget')
    head = DensityHead(*resources(hw))
    learners, log = {}, []
    for s in SEEDS:
        initial, samples, rewards, records = paired_inputs(s,frozen[s,0],state,head,archive)
        log.extend(records)
        old = fresh(s,state)
        old_stats, old_shift, old_s = one(old,state,initial,samples,rewards)
        reference = json.loads((OLD/f'trial/update{s}.json').read_bytes())
        require(all(reference[k]==v for k,v in old_stats.items()), 'V2 gradient replay')
        for j in (0,1):
            assert_equal(old[j].state_dict(),frozen[s,1][j].state_dict())
        learner = candidate(s,state)
        new_stats,new_shift,new_s = one(learner,state,initial,samples,rewards)
        checkpoint = snapshot(out,s,1,learner,commit,DRAWS)
        raw = torch.load(checkpoint,map_location='cpu',weights_only=True)
        restored = candidate(s,state)
        restored[0].load_state_dict(raw['model'])
        restored[1].load_state_dict(raw['optimizer'])
        require(raw['seed']==s and raw['commit']==commit and tuple(raw['draws'])==DRAWS
                and raw['updates']==1 and raw['gs']==8 and raw['scale']==vars(restored[2])
                and raw['fingerprint']==fingerprint(restored[0]), 'Wrong B state')
        replay = candidate(s,state)
        torch.set_rng_state(raw['torch_rng'])
        stats,shift,_ = one(replay,state,initial,samples,rewards)
        require(stats==new_stats and shift==new_shift, 'B replay mismatch')
        for j in (0,1):
            assert_equal(replay[j].state_dict(),restored[j].state_dict())
        for label, item in zip('IAB',(frozen[s,0],frozen[s,1],restored)):
            learners[s,label] = item
        dump(out/f'update{s}.json',dict(seed=s, prior_replayed=True, candidate_replayed=True,
             A=dict(**old_stats,shift=old_shift,step_s=old_s),
             B=dict(**new_stats,shift=new_shift,step_s=new_s,b=restored[0].b.detach().tolist())))
        print('REPLAY_OK',s,old_shift,new_shift,flush=True)
    table(out/'matched.csv',log)
    return learners
