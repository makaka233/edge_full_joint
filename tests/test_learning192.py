"""REBUILD192 D0 的独立梯度与执行审查。只使用现场生成的测试数据。"""
from itertools import product

import numpy as np
import pytest
import torch

from simulation.catalog192 import draw, provision
from simulation.world192 import STEP, World
from training.agent192 import Actor, Response, Trace, sample
from training.forecast192 import Forecast
from training.learn192 import Episode, paired_gradient, return_to_go
from training.management192 import config


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class TwoSites(torch.nn.Module):
    """一个阶段、两个节点。第二次部署观察第一次的完整部署矩阵。"""

    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([.31, -.76, .24], dtype=torch.double))

    def forward(self, state):
        a, b, c = self.theta
        return torch.stack((a + state*b, -a, c)), b.view(1)


# 每一步的四条隐路径，前两条主动停止，后两条得到同一矩阵且被迫停止。
PATHS = ((0, 2), (1, 2), (0, 1, 2), (1, 0, 2))


def tiny_trace(actor, state, path):
    first, second = path[:2]
    mask = np.array([[1, 1, 0], [first, 1-first, 1], [0, 0, 1]], bool)[:len(path)]
    dynamic = np.zeros((len(path), 3, 1))
    dynamic[1, 1-first, 0] = .5
    x = np.zeros((1, 2), np.uint8)
    x[0, list(path[:-1])] = 1
    # 行为概率独立于 Trace.replay，直接按两次二元选择写出。
    a, b, c = actor.theta.detach().numpy()
    odds = np.exp([a + state*b, -a])
    add, stop = odds[1-first]*np.exp(.5*b), np.exp(c)
    logp = [np.log(odds[first]/odds.sum()), np.log((stop if second == 2 else add)/(add+stop))]
    if len(path) == 3:
        logp.append(0.)
    return Trace(torch.tensor(state, dtype=torch.double), mask, dynamic, np.asarray(path),
                 np.asarray(logp), x, np.empty(0))


def matrix_probabilities(theta, state):
    """独立的矩阵边际概率，合并先后顺序不同的双副本路径。"""
    a, b, c = theta
    p = torch.sigmoid(2*a + state*b)
    only0 = p * torch.sigmoid(c + a - .5*b)
    only1 = (1-p) * torch.sigmoid(c - a - (state+.5)*b)
    return torch.stack((only0, only1, 1-only0-only1))


def test_exact_two_period_expectation():
    actor = TwoSites()
    # 末期成本依赖两次部署，不能仅用当前成本估计第一步的策略梯度。
    states = (-1., .4, 1.3)
    initial = torch.tensor([3., 8., 4.], dtype=torch.double)
    final = torch.tensor([[12., 3., 1.], [5., 2., 7.], [16., 8., 4.]], dtype=torch.double)
    next_cost = torch.stack([matrix_probabilities(actor.theta, s) @ row
                             for s, row in zip(states, final)])
    expected = matrix_probabilities(actor.theta, 0.) @ (initial + next_cost)
    exact, = torch.autograd.grad(expected, actor.theta)

    episodes = []
    for i, j in product(range(4), repeat=2):
        u, v = min(i, 2), min(j, 2)
        traces = [tiny_trace(actor, 0., PATHS[i]), tiny_trace(actor, states[u], PATHS[j])]
        p = np.exp(sum(t.lp for t in traces))
        tape = dict(history=np.zeros((2*STEP, 1)), frames=np.zeros((2*STEP, 5)),
                    exposure=np.array([[initial[u].item()], [final[u, v].item()]]))
        episodes.append((p, Episode(dict(hash=7), tape, traces, None)))
    assert sum(p for p, _ in episodes) == pytest.approx(1., abs=1e-14)
    raw_mean = torch.zeros_like(exact)
    unit_mean = torch.zeros_like(exact)
    for (pa, a), (pb, b) in product(episodes, repeat=2):
        g, info = paired_gradient(actor, a, b)
        assert info["max_error"] < 1e-12
        raw_mean += pa*pb*g
        unit_mean += pa*pb*g/(g.norm()+1e-12)
    torch.testing.assert_close(raw_mean, exact, rtol=1e-12, atol=1e-12)
    # 此例中逐对单位化后连期望方向也改变，不能沿用原始无偏结论。
    assert torch.nn.functional.cosine_similarity(unit_mean, exact, dim=0) < .999
    print(f"256 ordered pairs, max gradient error={float((raw_mean-exact).abs().max()):.3g}")


def real_episode(s, tape, actor, forecast, response, seed):
    rng = np.random.default_rng(seed)
    traces = []
    with World(s, 2*STEP, tape=tape, management=config(s, 100.)) as w, torch.no_grad():
        for _ in range(2):
            h = torch.from_numpy(w.history[None, :w.t]).float()
            rate = forecast(h, torch.tensor([w.t]))[0].double().numpy()
            t = sample(w, actor, response, rate, rng)
            replay = sample(w, actor, response, rate, None, fixed=t.ids)
            for name in ("ids", "logp", "mask", "dynamic", "x", "load"):
                np.testing.assert_array_equal(getattr(t, name), getattr(replay, name))
            pick, full = t.replay(actor)
            np.testing.assert_allclose(pick.numpy(), t.logp, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(torch.isfinite(full).numpy(), t.mask)
            np.testing.assert_allclose(full.exp().sum(1).numpy(), 1., atol=1e-12, rtol=0)
            assert t.ids[-1] == t.x.size
            np.testing.assert_array_equal(np.sort(t.ids[:-1]), np.flatnonzero(t.x))
            w.advance(t.x)
            np.testing.assert_array_equal(w.previous, t.x)
            traces.append(t)
        log = dict(exposure=np.stack(w.exposure), frames=w.out, history=w.history)
        np.testing.assert_allclose(log["exposure"].sum(), w.summary()["total"], rtol=1e-8)
        assert w.out[-1, 23] == 0
        return Episode(w.summary(), log, traces, None)


def test_physical_replay_and_accumulation():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(192021)
        actor, forecast = Actor(), Forecast()
    response = Response()
    # 非零测试曲线使动态 CPU 和通信项都参与概率重放，无需拟合或读检查点。
    response.table[:] = np.linspace(0., .4, response.table.shape[1])
    s = provision(draw("audit", 192021))
    tape = s.exogenous(2*STEP)
    a, b = [real_episode(s, tape, actor, forecast, response, seed) for seed in (31, 83)]
    assert a.row["hash"] == b.row["hash"]
    assert all(np.any(t.dynamic[..., 3]) and np.any(t.dynamic[..., 4]) for t in a.traces)
    g, info = paired_gradient(actor, a, b)
    # 独立按帧累计驻留面积，末期包含自然结清。用每笔成本乘此前全部
    # 决策的对数概率差，再一次反传，绕开训练代码的倒序累积与逐步梯度。
    gap = (a.tape["frames"][:, 3]-b.tape["frames"][:, 3]).reshape(2, STEP).sum(1)
    np.testing.assert_allclose(info["source_area_gap"], gap, rtol=2e-8, atol=1e-6)
    running, objective = 0., 0.
    for cost, ta, tb in zip(gap, a.traces, b.traces):
        running = running + ta.replay(actor)[0].sum() - tb.replay(actor)[0].sum()
        objective = objective + .5*cost*running
    reference = torch.cat([x.flatten() for x in torch.autograd.grad(objective, tuple(actor.parameters()))])
    assert reference.norm() > 0
    relative = float((g-reference).norm()/reference.norm())
    assert relative < 1e-8
    reverse, _ = paired_gradient(actor, b, a)
    torch.testing.assert_close(reverse, g, atol=1e-6, rtol=1e-12)
    print(f"4 deployments, max logp error={info['max_error']:.3g}, relative gradient error={relative:.3g}")
    b.tape["history"][0, 0, 0] += 1
    with pytest.raises(ArithmeticError, match="unaligned"):
        return_to_go(a, b)
