"""Mechanism checks only. No simulator runs or parameter updates."""
from itertools import permutations
import pickle

import numpy as np
import pytest
import torch

from training.actor204 import Actor
from training.cover204 import Cover


@pytest.fixture
def actor():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(717)
        return Actor()


def world(i=5, n=7):
    obs = dict(r=np.ones(i), s=np.linspace(.4, .8, i),
               ram=np.full(n, 2.), ssd=np.full(n, 1.5),
               pinned=np.zeros((i, n), dtype=bool))
    obs["pinned"][0, 0] = True
    return obs


def encode(x):
    # Frozen, nonconstant and prefix-dependent.
    return torch.from_numpy(np.sin(np.arange(x.size * 64).reshape(*x.shape, 64)
                                   + x[:, :, None]))


def test_path_law_and_replay(actor):
    obs = world()
    with torch.no_grad():
        sample = actor.roll(obs, encode, 24)
    path = pickle.loads(pickle.dumps(sample["trace"]))
    replay = actor.roll(obs, encode, 0, replay=path)
    assert replay["x"].dtype == np.int32
    np.testing.assert_array_equal(replay["x"], sample["x"])
    assert len(sample["snapshots"]) == 8
    assert len(sample["dist"]) == sample["x"].size
    for a, b in zip(sample["dist"], replay["dist"]):
        assert torch.isfinite(a).all()
        assert a.logsumexp(0).abs() < 1.e-12
        torch.testing.assert_close(a, b, rtol=0, atol=1.e-12)
    torch.testing.assert_close(sample["logp"], replay["logp"], rtol=0, atol=1.e-12)
    torch.testing.assert_close(actor.value(replay["qinput"]).flatten(), replay["q"])
    assert not replay["qinput"].requires_grad
    cover = Cover(obs)
    pending = set(range(cover.x.size))
    it = iter(sample["dist"])
    for m, (group, code) in enumerate(path["groups"]):
        assert group[0] == next(k for k in path["order"] if k in pending)
        pending.remove(group[0])
        total = 0.
        for pos in group[1:]:
            lp = next(it)
            assert len(lp) == len(pending)
            total += lp[sorted(pending).index(pos)]
            pending.remove(pos)
        modes = np.flatnonzero(cover.mask(group)).tolist()
        lp = next(it)
        assert len(modes) == len(lp)
        total += lp[modes.index(code)]
        assert abs(total - sample["logp"][m]) < 1.e-12
        cover.commit(group, code)
    np.testing.assert_array_equal(cover.x, replay["x"])
    assert not pending
    replay["logp"].sum().backward()
    assert all(p.grad is None for p in actor.value.parameters())
    for part in (actor.elements, actor.relation, actor.gru, actor.policy):
        assert all(torch.isfinite(p.grad).all() for p in part.parameters())
        assert any(p.grad.norm() > 0 for p in part.parameters())
    actor.zero_grad(set_to_none=True)
    replay["q"].sum().backward()
    assert all(p.grad is None for name, p in actor.named_parameters()
               if not name.startswith("value."))
    assert all(p.grad is not None for p in actor.value.parameters())


@torch.no_grad()
def test_branch_keeps_auxiliary_and_only_selected_prefix(actor):
    obs = world()
    parent = actor.roll(obs, encode, 60)
    trace = parent["trace"]
    child = actor.roll(obs, encode, 61, prefix=(trace, 4))
    for key in ("noise", "order"):
        np.testing.assert_array_equal(trace[key], child["trace"][key])
    assert trace["groups"][:4] == child["trace"]["groups"][:4]
    assert trace["groups"][4:] != child["trace"]["groups"][4:]
    assert torch.equal(parent["logp"][:4], child["logp"][:4])
    same = actor.roll(obs, encode, 62, prefix=(trace, len(trace["groups"])))
    np.testing.assert_array_equal(same["x"], parent["x"])
    bad = pickle.loads(pickle.dumps(trace))
    bad["groups"][0] = (bad["groups"][0][0], 32)
    with pytest.raises(ValueError, match="support"):
        actor.roll(obs, encode, 63, replay=bad)
    with pytest.raises(ValueError):
        actor.roll(obs, encode, 64, prefix=(trace, -1))


def test_enumerate_path_support_and_score_identity(actor):
    # A fixed anchor, all orderings of the three other positions and every
    # feasible pattern. Conditional path mass must be one with zero derivative.
    obs = world(2, 2)
    obs["pinned"][:] = False
    obs["ram"][:] = 1.
    path = dict(order=np.arange(4), noise=np.arange(16) / 16)
    terms = []
    support = set()
    for tail in permutations([1, 2, 3]):
        group = (0,) + tail
        for code in range(16):
            x = np.zeros(4, dtype=np.int32)
            x[list(group)] = [(code >> k) & 1 for k in range(4)]
            if not (x.reshape(2, 2).sum(0) <= 1).all() or not x.reshape(2, 2).any(1).all():
                continue
            path["groups"] = [(group, code)]
            out = actor.roll(obs, encode, 1, replay=path)
            np.testing.assert_array_equal(out["x"].flatten(), x)
            terms.append(out["logp"].sum().exp())
            support.add(tuple(x))
    assert len(terms) == 12 and len(support) == 2
    mass = torch.stack(terms).sum()
    assert abs(mass.item() - 1.) < 1.e-12
    mass.backward()
    assert max(p.grad.abs().max() for p in actor.parameters() if p.grad is not None) < 1.e-12


def test_replayed_policy_directional_derivative(actor):
    obs = world(3, 4)
    out = actor.roll(obs, encode, 77)
    path = out["trace"]
    out["logp"].sum().backward()
    p = actor.policy[0].weight
    vector = p.grad / p.grad.norm()
    # Functional calls use displaced copies, never an optimizer or a training loop.
    class Replay(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self):
            return self.net.roll(obs, encode, 111, replay=path)["logp"].sum()

    wrapper = Replay(actor)
    eps = 1.e-5
    with torch.no_grad():
        def displaced(h):
            return torch.func.functional_call(wrapper, {"net.policy.0.weight": p + h * vector}, ())
        estimate = (displaced(eps) - displaced(-eps)) / (2 * eps)
    torch.testing.assert_close(estimate, p.grad.norm(), rtol=1.e-7, atol=1.e-8)



def test_short_group_pinned_room_charged_once_and_fields_aligned(actor):
    obs = dict(r=np.array([1., 2., 3.]), s=np.array([4., 2., 1.]),
               ram=np.array([9.]), ssd=np.array([10.]),
               pinned=np.array([[1], [0], [0]], dtype=bool))
    # All slots share a host. The only feasible code includes all three bits.
    result = actor.roll(obs, lambda x: encode(x).float(), 119)
    assert result["trace"]["groups"][0][1] == 7
    features = result["qinput"][0].numpy()
    np.testing.assert_array_equal(features[256:260], [1, 1, 1, 0])
    np.testing.assert_allclose(features[260:268], [1 / 3, .3] * 3 + [0, 0])
    np.testing.assert_allclose(features[268:276], [8 / 9, .6] * 3 + [0, 0])
    np.testing.assert_array_equal(features[276:284], [0] * 4 + [1, 1, 1, 0])
    assert result["dist"][-1].item() == 0.
