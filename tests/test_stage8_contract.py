import json
import torch
import pytest
from pathlib import Path
from types import SimpleNamespace
from edge_joint.multiscale.representative import RegenerativeGate
from research.MULTISCALE.representative_joint import update_d_block,deterministic_id
from research.MULTISCALE.stage8_summary import analyze_seed,summarize


def test_unexecuted_deployment_has_no_gradient():
    d=torch.nn.Linear(1,1,bias=False)
    opt=torch.optim.SGD(d.parameters(),lr=.1)
    agent=SimpleNamespace(d=d,dopt=opt,d_updates=0)
    result,ema=update_d_block(agent,[],[dict(gs=0,reward_sampled=-3.0)],
                              baseline=-2.,previous_ema=None)
    assert not result['updated'] and agent.d_updates==0
    assert ema is None


def test_rejected_sample_never_produces_d_update():
    d=torch.nn.Linear(1,1,bias=False)
    opt=torch.optim.SGD(d.parameters(),lr=.1)
    agent=SimpleNamespace(d=d,dopt=opt,d_updates=0)
    logp=d(torch.ones(1)).sum()
    result,_=update_d_block(agent,[dict(gs=0,layout='layout-A',logp=logp)],
        [dict(gs=0,reward_sampled=None,executed_layout='layout-A')],
        baseline=-4.,previous_ema=None)
    assert not result['updated'] and agent.d_updates==0


def test_actual_executed_d_logp_updates_original_torch_weights():
    d=torch.nn.Linear(1,1,bias=False)
    opt=torch.optim.SGD(d.parameters(),lr=.1)
    agent=SimpleNamespace(d=d,dopt=opt,d_updates=0)
    w=d.weight.detach().clone()
    logp=d(torch.ones(1)).sum()
    result,_=update_d_block(agent,[dict(gs=0,layout='layout-A',logp=logp)],
        [dict(gs=0,reward_sampled=-3.,executed_layout='layout-A')],
        baseline=-4.,previous_ema=None)
    assert result['updated'] and agent.d_updates==1
    assert not torch.equal(w,d.weight.detach())


def test_d_mismatched_layout_is_rejected_not_rewarded():
    d=torch.nn.Linear(1,1,bias=False)
    agent=SimpleNamespace(d=d,dopt=torch.optim.SGD(d.parameters(),lr=.1),d_updates=0)
    with pytest.raises(Exception,match='executed'):
        update_d_block(agent,[dict(gs=0,layout='A',logp=d(torch.ones(1)).sum())],
          [dict(gs=0,reward_sampled=-2.,executed_layout='B')],baseline=0.,previous_ema=None)


def test_stage8_summary_refuses_full_7200_promotion_even_if_rows_exist(tmp_path):
    seed=20261113
    base=tmp_path/f'seed_{seed}';base.mkdir()
    trajectory=deterministic_id(seed,0,'train')
    (base/f'seed_{seed}_summary.json').write_text(json.dumps(dict(
        status='complete_sampled_objective',counts=dict(D=2,S=100,T=4))))
    with (base/f'seed_{seed}_train.jsonl').open('w') as f:
        for i in range(168):
            f.write(json.dumps(dict(trajectory=trajectory,gs=i,
                reward_sampled=-3.0, reward_raw_full_7200=None,risk=False,
                probe_seconds=96.))+'\n')
    for checkpoint in (0,168):
        with (base/f'seed_{seed}_eval.jsonl').open('a') as f:
            for j in range(8):
                f.write(json.dumps(dict(checkpoint=checkpoint,
                    reward_sampled=-3. if checkpoint==0 else -2.,
                    e2e_sampled=.4 if checkpoint==0 else .3))+'\n')
    z=analyze_seed(base,seed,168)
    assert z['operational_168_336_sampled_pass']
    assert z['sampled_independent_improvement']
    assert not z['7200s_scientific_acceptance']
    assert not summarize(tmp_path,168,(seed,))['production_promotion_allowed']


def test_trajectory_ids_distinct_for_two_168_block_plans():
    assert deterministic_id(13,0,'train') != deterministic_id(13,1,'train')
