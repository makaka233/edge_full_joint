"""One on-policy update of the existing urban graph policy. No simulator calls."""
from dataclasses import asdict
from hashlib import sha256

import torch

from edge_d.graph_action import Proposal, gaussian_log_density
from edge_d.score_calibration import StartupScale
from edge_d.urban_graph import UrbanGraphPolicy
from .environment_b_pair import require
from .urban_graph_audit import fingerprint


def fresh(seed, state):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = UrbanGraphPolicy().eval()
    with torch.no_grad():
        scale = StartupScale.fit(model.scores(state))
    return model, torch.optim.Adam(model.parameters(), lr=3e-4), scale


def snapshot(out, seed, version, learner, commit, draws):
    model, opt, scale = learner
    path = out/f's{seed}_v{version}.pt'
    with path.open('xb') as f:
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                        scale=asdict(scale), seed=seed, updates=version, gs=8*version,
                        commit=commit, draws=draws, fingerprint=fingerprint(model),
                        torch_rng=torch.get_rng_state()), f)
    return path


def restore(path, state, commit, seed, version):
    raw = torch.load(path, weights_only=True, map_location='cpu')
    require((raw['seed'], raw['updates'], raw['gs'], raw['commit']) ==
            (seed, version, 8*version, commit), 'Wrong training identity')
    model, opt, scale = fresh(seed, state)
    require(asdict(scale) == raw['scale'], 'Startup offset changed')
    if version == 0:
        require(fingerprint(model) == raw['fingerprint'], 'Wrong initial model')
    model.load_state_dict(raw['model'])
    opt.load_state_dict(raw['optimizer'])
    require(fingerprint(model) == raw['fingerprint'], 'Restored parameters changed')
    torch.set_rng_state(raw['torch_rng'])
    return model, opt, scale


def assert_equal(a, b):
    if isinstance(a, dict):
        require(a.keys() == b.keys(), 'Different optimizer or parameter keys')
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            assert_equal(x, y)
    elif isinstance(a, torch.Tensor):
        require(torch.equal(a, b), 'Tensor mismatch')
    else:
        require(a == b, 'Optimizer setting mismatch')


def replay_proposal(scores, scale, draw, action):
    """Recreate the continuous policy only. Never re-run a solver or a rollout here."""
    offset, sigma = scale.parameters('B')
    mean = scores.double() - offset
    noise = torch.randn(mean.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(draw))
    z = mean.detach().clone().add_(noise, alpha=sigma)
    require(torch.equal(z, action.latent), 'RNG or initial policy changed')
    return Proposal(action.solution, mean, z, gaussian_log_density(mean, z, sigma))


def loss_and_direction(actions, rewards):
    """Rows (0,1), (2,3), ... are independent draws on a common exogenous tape."""
    n = len(rewards)
    require(n == len(actions) == 8, 'Incomplete update')
    baseline = [rewards[i ^ 1] for i in range(n)]
    losses = [a.score_loss(r, b) for a, r, b in zip(actions, rewards, baseline)]
    direct = sum((rewards[i]-rewards[i+1]) * (actions[i].latent-actions[i+1].latent)
                 for i in range(0, n, 2)) / (.5**2 * n)
    return torch.stack(losses).mean(), direct.detach(), baseline


def update(learner, scores, actions, rewards):
    model, opt, _ = learner
    loss, direction, baseline = loss_and_direction(actions, rewards)
    params = list(model.parameters())
    opt.zero_grad(set_to_none=True)
    expected = torch.autograd.grad(-(scores.double()*direction).sum(), params, retain_graph=True)
    loss.backward()
    g = torch.cat([p.grad.flatten() for p in params])
    direct = torch.cat([p.flatten() for p in expected])
    torch.testing.assert_close(g, direct, atol=2e-6, rtol=1e-5)
    before = torch.cat([p.detach().flatten() for p in params])
    norm = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True).item()
    opt.step()
    after = torch.cat([p.detach().flatten() for p in params])
    require(torch.isfinite(after).all() and all(opt.state[p]['step'].item() == 1 for p in params),
            'Invalid optimizer step')
    return dict(rewards=rewards, baseline=baseline,
                advantages=[r-b for r,b in zip(rewards, baseline)],
                loss=loss.item(), max_direction_error=float((g-direct).abs().max()),
                gradient_sha256=sha256(g.numpy()).hexdigest(), raw_gradient_norm=norm,
                clipped_norm=torch.cat([p.grad.flatten() for p in params]).norm().item(),
                parameter_step_norm=(after-before).norm().item(), model_after=fingerprint(model))
