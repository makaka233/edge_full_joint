"""V5 control A. Continue the low-noise V4 update with the same Adam state."""
from hashlib import sha256
import math

import torch

from .environment_b_pair import require
from .urban_graph_audit import fingerprint
from .urban_step_review import components
from .urban_v4_step import _replay, step as first_step


def _clock(opt, params, version):
    require(isinstance(opt, torch.optim.Adam) and len(opt.param_groups) == 1
            and opt.param_groups[0]['lr'] == 3e-4
            and list(map(id, opt.param_groups[0]['params'])) == list(map(id, params)),
            'Wrong control optimizer or parameters')
    if not version:
        require(not opt.state, 'Expected fresh control optimizer')
        return
    require(len(opt.state) == len(params) and all(
        p in opt.state and opt.state[p]['step'].item() == version and
        all(opt.state[p][k].shape == p.shape for k in ('exp_avg', 'exp_avg_sq'))
        for p in params), 'Missing Adam moments or inconsistent control clock')


@torch.enable_grad()
def step(learner, state, draws, actions, rewards, version):
    """Version counts completed updates. Each adjacent pair shares a demand tape."""
    require(type(version) is int and 0 <= version < 8, 'Unexpected control version')
    model, opt, scale = learner
    params = list(model.parameters())
    _clock(opt, params, version)
    if version == 0:
        stats = first_step(learner, state, 'low', draws, actions, rewards)
        _clock(opt, params, 1)
        return stats

    require(len(draws) == len(set(draws)) == len(actions) == len(rewards) == 8,
            'Need four independent pairs and eight distinct keys')
    rewards = list(map(float, rewards))
    require(all(map(math.isfinite, rewards)), 'Nonfinite control reward')
    offset, sigma = scale.parameters('D')
    before = fingerprint(model)
    old_b = model.b.detach().clone()
    mean = model.scores(state).double() - offset
    live = [_replay(mean, sigma, k, a) for k, a in zip(draws, actions, strict=True)]
    baseline = [rewards[i ^ 1] for i in range(8)]
    advantages = [r-b for r, b in zip(rewards, baseline)]
    loss = torch.stack([a.score_loss(r, b) for a, r, b in zip(live, rewards, baseline)]).mean()
    h = sum(advantages[i] * (live[i].latent-live[i+1].latent)
            for i in range(0, 8, 2)) / (8 * sigma**2)
    opt.zero_grad(set_to_none=True)
    direct = torch.autograd.grad(-(mean*h).sum(), params, retain_graph=True)
    loss.backward()
    g = torch.cat([p.grad.flatten() for p in params])
    expected = torch.cat([p.flatten() for p in direct])
    torch.testing.assert_close(g, expected, atol=2e-6, rtol=1e-5)
    initial = torch.cat([p.detach().flatten() for p in params])
    norm = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
    clipped = torch.cat([p.grad.flatten() for p in params]).norm()
    opt.step()
    _clock(opt, params, version + 1)
    final = torch.cat([p.detach().flatten() for p in params])
    require(torch.isfinite(final).all(), 'Nonfinite control parameters')
    with torch.no_grad():
        shift = (model.scores(state).double() - offset) - mean
        row = shift.mean(1, keepdim=True)
        # After the first step Adam has momentum. Check the incremental row displacement.
        require(torch.allclose(row[:, 0], model.b-old_b, atol=1e-12, rtol=0),
                'Control score shift escaped row coordinates')
        residual = shift-row
        changes = components(shift.numpy())
        changes.update(within_stage_rms=float(residual.square().mean().sqrt()),
                       max_row_shift=float(row.abs().max()),
                       gradient_inner_position=float((h*residual).sum()),
                       gradient_inner_total=float((h*shift).sum()),
                       latent_kl=float(shift.square().sum() / (2 * sigma**2)))
    return dict(mode='low', sigma=sigma, draws=list(draws), score_variance=1/sigma**2,
                log_density=[a.log_density.item() for a in live], rewards=rewards,
                baseline=baseline, advantages=advantages, loss=loss.item(),
                max_direction_error=float((g-expected).abs().max()),
                gradient_sha256=sha256(g.numpy()).hexdigest(), raw_gradient_norm=norm.item(),
                clipped_norm=clipped.item(), parameter_step_norm=(final-initial).norm().item(),
                model_before=before, model_after=fingerprint(model), shift=changes)
