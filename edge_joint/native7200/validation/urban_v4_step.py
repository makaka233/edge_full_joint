"""One V4 paired update from verified physical returns. No simulation or solver."""
from hashlib import sha256
import math

import torch

from edge_d.graph_action import Proposal, gaussian_log_density
from .environment_b_pair import require
from .urban_graph_audit import fingerprint
from .urban_step_review import components


def _replay(mean, sigma, key, action):
    """Keep the realized draw fixed when differentiating its continuous log density."""
    noise = torch.randn(mean.shape, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(key))
    z = mean.detach().clone().add_(noise, alpha=sigma)
    logp = gaussian_log_density(mean, z, sigma)
    require(torch.equal(mean.detach(), action.mean) and torch.equal(z, action.latent)
            and action.log_density is not None and torch.equal(logp.detach(), action.log_density),
            f'Wrong policy, key or density for draw {key}')
    return Proposal(action.solution, mean, z, logp)


@torch.enable_grad()
def step(learner, state, mode, draws, actions, rewards):
    """Use adjacent independent samples on each common tape as reciprocal baselines."""
    model, opt, scale = learner
    require(mode in ('high', 'low'), 'Unknown V4 noise arm')
    require(len(draws) == len(set(draws)) == len(actions) == len(rewards) == 8,
            'Need four independent pairs and eight distinct keys')
    require(not opt.state and all(group['lr'] == 3e-4 for group in opt.param_groups)
            and not model.b.detach().count_nonzero(), 'Expected fresh V4 learner')
    rewards = list(map(float, rewards))
    require(all(map(math.isfinite, rewards)), 'Nonfinite V4 reward')
    offset, sigma = scale.parameters('B' if mode == 'high' else 'D')
    before = fingerprint(model)
    mean = model.scores(state).double() - offset
    live = [_replay(mean, sigma, k, a) for k, a in zip(draws, actions, strict=True)]
    baseline = [rewards[i ^ 1] for i in range(8)]
    advantages = [r-b for r, b in zip(rewards, baseline)]
    loss = torch.stack([a.score_loss(r, b) for a, r, b in zip(live, rewards, baseline)]).mean()
    # Independent check in score space, then pull back by the live network Jacobian.
    h = sum(advantages[i] * (live[i].latent-live[i+1].latent)
            for i in range(0, 8, 2)) / (8 * sigma**2)
    params = list(model.parameters())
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
    final = torch.cat([p.detach().flatten() for p in params])
    require(torch.isfinite(final).all() and all(opt.state[p]['step'].item() == 1 for p in params),
            'Invalid V4 Adam step')

    with torch.no_grad():
        shift = (model.scores(state).double() - offset) - mean
        row = shift.mean(1, keepdim=True)
        require(float(model.b.abs().max()) <= .00030001
                and torch.allclose(row[:, 0], model.b, atol=1e-12, rtol=0),
                'V4 row displacement escaped count coordinates')
        residual = shift - row
        changes = components(shift.numpy())
        changes.update(within_stage_rms=float(residual.square().mean().sqrt()),
                       max_row_shift=float(row.abs().max()),
                       gradient_inner_position=float((h*residual).sum()),
                       gradient_inner_total=float((h*shift).sum()),
                       latent_kl=float(shift.square().sum() / (2 * sigma**2)))
    return dict(mode=mode, sigma=sigma, draws=list(draws), score_variance=1/sigma**2,
                log_density=[a.log_density.item() for a in live], rewards=rewards,
                baseline=baseline, advantages=advantages, loss=loss.item(),
                max_direction_error=float((g-expected).abs().max()),
                gradient_sha256=sha256(g.numpy()).hexdigest(), raw_gradient_norm=norm.item(),
                clipped_norm=clipped.item(), parameter_step_norm=(final-initial).norm().item(),
                model_before=before, model_after=fingerprint(model), shift=changes)
