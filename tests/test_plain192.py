"""Single-CPU, in-memory H8 control checks. No simulator, learning or files."""
from hashlib import sha256
import importlib.util
import inspect
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import stagebalance192 as full
from training.learn192 import paired_gradient
from training.linear192 import LinearActor

if importlib.util.find_spec("training.plain192") is None:
    from training import plain192_draft as control
else:
    from training import plain192 as control


@pytest.fixture(autouse=True)
def isolated():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def test_shared_schedule_and_physics():
    assert inspect.getsource(control.training) == inspect.getsource(full.training)
    assert control.training.__globals__ is not full.training.__globals__
    assert control.initial is not full.initial and control.save is not full.save
    for name in ("run", "weights", "optimize", "forecast_step", "learn_response",
                 "provision", "draw", "key", "add_json", "vector", "check_finite",
                 "vector_to_parameters", "start", "write"):
        assert getattr(control, name) is getattr(full, name)
    assert inspect.unwrap(full.run).__globals__["execute"] is full.execute
    assert inspect.unwrap(full.execute).__globals__["draw_trace"] is full.draw_trace
    assert full.training.__globals__["initial"] is full.initial
    assert full.validate.__globals__["frozen"] is full.frozen


def test_same_demand_rng_and_independent_actor():
    seed = 192941
    net, forecast, opt, response = control.initial(seed)
    state = torch.get_rng_state().clone()
    peer, reference, full_opt, other = full.initial(seed)
    assert torch.equal(state, torch.get_rng_state())
    assert type(net) is LinearActor and control.vector(net).numel() == 30
    assert control.vector(peer).numel() == 3387
    assert torch.equal(control.vector(forecast), control.vector(reference))
    assert opt.state_dict() == full_opt.state_dict()
    assert all(torch.equal(x, other.state()[k]) for k, x in response.state().items())
    assert response.work and response.extend and not response.unit and not response.scale
    assert not response.table.any()
    # Calls on independent seeds must not contaminate a repeated initialization.
    alternate = control.initial(seed+1)
    assert not torch.equal(control.vector(net), control.vector(alternate[0]))
    repeat = control.initial(seed)
    assert torch.equal(control.vector(net), control.vector(repeat[0]))
    assert torch.equal(control.vector(forecast), control.vector(repeat[1]))
    b, c = net(torch.randn((22, 32, 18), dtype=torch.double))
    assert b.shape == (705,) and c.shape == (705, 11)
    assert torch.equal(c[:-1], net.dynamic.expand(704, -1)) and not c[-1].any()


def likelihood(tr, theta):
    """Independent NumPy row-then-location oracle for a fixed legal path."""
    n = tr.x.shape[1]
    b = (tr.z.numpy()@theta[:18]).ravel()-np.log(n)
    d = tr.dynamic[:, :-1]*theta[18:29]
    valid = tr.mask[:, :-1].reshape(len(tr.ids), 22, n)
    logits = (b+d.sum(-1)).reshape(valid.shape)
    no_cpu = (b+d[..., [0, 1, 2, 4, 6, 8, 10]].sum(-1)).reshape(valid.shape)
    first = np.zeros((len(tr.ids), 22), int)
    first[np.arange(1, len(tr.ids)), tr.ids[:-1]//n] = 1
    rows = np.where(first.cumsum(0)[:, :, None] == 0, no_cpu, logits)
    mass = np.logaddexp.reduce(np.where(valid, rows, -np.inf), axis=2)
    norm = np.logaddexp.reduce(np.where(valid, logits, -np.inf), axis=2)
    stop = np.where(tr.mask[:, -1], theta[-1], -np.inf)
    z = np.logaddexp(stop, np.logaddexp.reduce(mass, axis=1))
    t = np.arange(len(tr.ids)-1)
    i, j = np.divmod(tr.ids[:-1], n)
    return np.r_[mass[t, i]-z[t]+logits[t, i, j]-norm[t, i], stop[-1]-z[-1]]


def demo_trace(rng, theta):
    # Stage zero visits all nodes, then has no live choices. Include both
    # interactions with an occupied row and a voluntary final STOP.
    ids = np.r_[0, 1, 2, 3*rng.permutation(np.arange(1, 22))+rng.integers(3, size=21), 66]
    ids = ids.astype(np.int64)
    x = np.zeros((22, 3), np.uint8)
    z = torch.from_numpy(rng.normal(size=(22, 3, 18)))
    masks = np.zeros((len(ids), 67), dtype=bool)
    dynamic = np.zeros((len(ids), 67, 11))
    for k, j in enumerate(ids):
        masks[k, :-1] = x.ravel() == 0
        masks[k, -1] = x.any(1).all()
        assert masks[k, j]
        d = dynamic[k, :-1].reshape(22, 3, 11)
        d[:, :, 0] = np.log1p(x.sum(1, keepdims=True))
        d[:, :, 1] = np.log1p(x.sum(0))
        d[:, :, 2] = np.log1p(k/22)
        delta = rng.normal(size=(22, 3, 2))
        d[:, :, 3:5] = delta-delta.mean(1, keepdims=True)
        d[:, :, 5:7] = delta.mean(1, keepdims=True)
        d[:, :, 7:11] = d[:, :, 3:7]*x.any(1)[:, None, None]
        if j < x.size:
            x.flat[j] = 1
    tr = full.AdjustedTrace(z, masks, dynamic, ids, None, x, np.zeros(3))
    tr.logp = likelihood(tr, theta)
    return tr


def test_logprob_and_all_thirty_paired_gradient_entries():
    actor = control.initial(192941)[0]
    theta = control.vector(actor).numpy()
    rng = np.random.default_rng(14255)
    history = np.zeros((24, 32, 8), dtype=np.int32)

    def episode():
        return SimpleNamespace(row={"hash": 1}, traces=[demo_trace(rng, theta) for _ in range(3)],
                               tape=dict(exposure=rng.uniform(.1, 3., size=(3, 4)), history=history,
                                         frames=np.zeros((24, 24))))
    a, b = episode(), episode()
    g, report = paired_gradient(actor, a, b)
    assert report["max_error"] < 1.e-12
    area_gap = (a.tape["exposure"]-b.tape["exposure"]).sum(1)

    def objective(v):
        # Sum each physical cost difference against all scores through its
        # own step. Independent of the learner's reverse cumulative formula.
        delta = [likelihood(t, v).sum()-likelihood(r, v).sum()
                 for t, r in zip(a.traces, b.traces, strict=True)]
        return .5*area_gap@np.cumsum(delta)

    eps = 1.e-5
    numerical = np.array([(objective(theta+d)-objective(theta-d))/(2*eps)
                          for d in eps*np.eye(30)])
    assert np.linalg.norm(numerical[25:29]) > 1.e-5 and abs(numerical[29]) > 1.e-5
    np.testing.assert_allclose(g.numpy(), numerical, atol=2.e-8, rtol=2.e-8)
    # A shared CPU row mean cancels before coverage. After coverage its
    # interaction equals the mean. Both parameters remain for budget parity.
    assert g[18+5].item() == pytest.approx(g[18+9].item(), abs=1.e-12)
    delta = np.zeros(30)
    delta[18+5], delta[18+9] = 1., -1.
    assert objective(theta+delta) == pytest.approx(objective(theta), abs=1.e-11)
    np.testing.assert_array_equal(control.vector(actor).numpy(), theta)
    print("max logp", report["max_error"], "max gradient absolute error", max(abs(numerical-g.numpy())))


def encode(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def sample_state(u=2):
    args = control.initial(781)
    rng = np.random.default_rng(14251)
    counts = rng.integers(7, 100, size=(2*u, 8), dtype=np.int64)
    pop = rng.integers(1, 100, size=(2*u, 8, 2), dtype=np.int64)
    return control.checkpoint(u, *args, 781, counts, pop)


@pytest.mark.parametrize("u", (0, 2))
def test_checkpoint_and_opening_roundtrip(u):
    state = sample_state(u)
    raw = encode(state)
    torch.manual_seed(456)
    before = torch.get_rng_state().clone()
    (net, fore, response, counts, beta), sha = control.restore(raw, u, 781)
    assert torch.equal(before, torch.get_rng_state())
    assert sha == sha256(raw).hexdigest()
    assert not net.training and not fore.training
    assert response.work and response.extend
    for actual, saved in ((net.state_dict(), state["actor"]), (fore.state_dict(), state["forecast"]),
                          (response.state(), state["response"])):
        assert set(actual) == set(saved)
        assert all(torch.equal(v, saved[k]) for k, v in actual.items())
    np.testing.assert_array_equal(counts, state["counts"].numpy())
    if u:
        np.testing.assert_array_equal(beta, full.weights(state["population"].numpy(), counts))
    else:
        assert beta is None


def test_incompatible_sources_and_corruption():
    state = sample_state()
    for alt in ("H8", "H7", "H6_linear", "H6"):
        with pytest.raises(ValueError, match="identity"):
            control.restore(encode(dict(state, variant=alt)), 2, 781)
    for u, seed in ((1, 781), (2, 0)):
        with pytest.raises(ValueError, match="identity"):
            control.restore(encode(state), u, seed)
    for change in (dict(population=state["population"][:-1]), dict(counts=state["counts"].double()),
                   dict(actor=full.initial(781)[0].state_dict()),
                   dict(actor={**state["actor"], "stop": torch.tensor([float("nan")], dtype=torch.double)})):
        with pytest.raises(ValueError):
            control.restore(encode(dict(state, **change)), 2, 781)
    state["response"]["table"][0, 1] = .5
    with pytest.raises(AssertionError):
        control.restore(encode(state), 2, 781)
    with pytest.raises(ValueError, match="30 shared"):
        control.checkpoint(0, *full.initial(781), 781, np.zeros((0, 8)), np.zeros((0, 8, 2)))


def test_committed_prefix_and_distinct_commands():
    learn = "learn --run h8_linear --seed 781 --pairs 2 --steps 12 --updates 1536 --workers 4".split()
    argv = ["deployment.py", "study192", "plain", *learn]
    assert control._source(dict(argv=argv), "h8_linear", 1536) == 781
    for name in ("stagebalance", "compact", "ensemble", "admission"):
        with pytest.raises(ValueError):
            control._source(dict(argv=[*argv[:2], name, *learn]), "h8_linear", 1)
    with pytest.raises(ValueError):
        control._source(dict(argv=argv), "h8_linear", 1537)
    control._committed(io.BytesIO(b'{"update":1}\n{"update":2}\n'), 2)
    for bad in (b'', b'{"update":1}', b'{"update":2}\n'):
        with pytest.raises(ValueError):
            control._committed(io.BytesIO(bad), 1)
    val = "validate --run panel --source h8_linear --steps 336 --first 36 --systems 8 --workers 1 --at".split()
    assert control.parse([*val, "0", "1536"]).at == [0, 1536]
    for bad in (["0", "0"], ["-1"]):
        with pytest.raises(ValueError):
            control.parse([*val, *bad])


def test_eval_hashes_and_request_weighting():
    files = {name+"192.py": "same" for name in
             ("plain", "compact", "linear", "stagebalance", "agent", "admission", "catalog", "world", "learn")}
    source = dict(dll="common.dll", hashes=files)
    control._version(source, dict(source, hashes={**files, "independent192.py": "added"}))
    for other in (dict(source, hashes={**files, "stagebalance192.py": "different"}),
                  dict(source, dll="other.dll"), dict(source, world_dll="other.dll")):
        with pytest.raises(ValueError):
            control._version(source, other)
    rows = [dict(requests=90, total=9., delay=.1, backlog=10000, copies=45.),
            dict(requests=10, total=200., delay=20., backlog=10001, copies=95.)]
    assert control._aggregate(rows) == dict(requests=100, delay=2.09, median=10.05,
                                             peak=10001, severe=1, copies=70., cases=2)
    with pytest.raises(ValueError):
        control._aggregate([])
