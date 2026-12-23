"""REBUILD149: conditional two-host placement audit. No model or weight loading."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch

from agents.deployment.distribution import Action, sample_subset
from training.environment import Environment
from training.learning import reward
from training.rollout import advance, pairing, stamp, summarize, unpack

ROOT = Path("runs/results/REBUILD149")
SOURCE = ROOT.parent / "REBUILD148/REBUILD148-results-20261223-145156.zip"
DIGEST = "0a1c8ae7780e9ace5b463c692a27e03cbd58a79c98835b0ec9cb68f48f3e33a0"
PAIRS = list(combinations(range(4), 2))
DESIGN = np.eye(4)[np.array(PAIRS)].sum(1)
MATCH = np.array([[0, 5], [1, 4], [2, 3]])  # AB/CD, AC/BD, AD/BC
LIMIT = 600


def pair_log_probs(nodes, interaction):
    """Exact law conditional on four legal hosts and two extra copies."""
    scores = 6 * torch.tanh(nodes.double()/6)
    return (scores[torch.tensor(PAIRS)].sum(1) + interaction).log_softmax(0)


def check_laws():
    x = torch.tensor([.8, -.3, .5, -.2], dtype=torch.double, requires_grad=True)
    b = torch.zeros(6, dtype=x.dtype, requires_grad=True)
    base = pair_log_probs(x, b)
    # Force each possible path through the unchanged REBUILD148 subset sampler.
    for j, mask in enumerate(torch.tensor(DESIGN, dtype=torch.bool)):
        u = torch.where(mask, 0., .999999).double()[None]
        subset, lp = sample_subset(x[None], torch.ones_like(u, dtype=torch.bool),
                                   torch.tensor([2]), u)
        assert torch.equal(subset[0], mask)
        torch.testing.assert_close(lp[0], base[j])
        torch.testing.assert_close(torch.autograd.grad(lp.sum(), x)[0],
                                   torch.autograd.grad(base[j], x, retain_graph=True)[0])
    y = torch.tensor([1., -1., -1., -1., -1., 1.], dtype=x.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(pair_log_probs, (x, y))
    p = pair_log_probs(x*0, y).exp()
    assert p.min() > 0 and p[0] == p[5] and p[0] > p[1:5].max()
    torch.testing.assert_close(torch.tensor(DESIGN).T @ p, torch.full((4,), .5, dtype=x.dtype))
    return dict(gradcheck=True, original_paths=6, example_prob=p.detach().tolist())


def candidates(version):
    assert sha256(SOURCE.read_bytes()).hexdigest() == DIGEST
    groups, frequency = [], {}
    with ZipFile(SOURCE) as z:
        base = "run-20261223-115730-99abb7/"
        assert z.testzip() is None
        status = json.loads(z.read(base+"status.json"))
        assert status["state"] == "done" and status["version"]["engine"] == version["engine"]
        for name in ("training/rollout.py", "training/environment.py", "training/learning.py",
                     "agents/deployment/distribution.py", "configs/deployment.json"):
            assert version["source"][name] == status["version"]["source"][name]
        for model in status["config"]["seeds"]:
            group, counts = [], []
            for u in range(193, 257):
                for window in json.loads(z.read(base+f"{model}-train-{u:04}.json"))["transitions"]:
                    for v in window:
                        counts.extend(v["copies"])
                        if v["period"] == 1:
                            group.append(dict(v, model=model, update=u))
            np.random.default_rng([14901, model]).shuffle(group)
            groups.append(group)
            frequency[model] = dict(rows=len(counts), three=counts.count(3),
                                    three_or_more=sum(c >= 3 for c in counts))
    return groups, frequency


def prepare(dll, needs, groups):
    seen, plan, source = set(), [], {}
    while len(plan) < 96:
        group = groups[len(plan) % 2]
        if not group:
            break
        v = group.pop()
        seed = v["seed"]
        if seed in seen:
            continue
        matrix = unpack(v["packed"])
        assert matrix.sum(1).tolist() == v["copies"]
        rng = np.random.default_rng([14902, seed])
        with Environment(dll, seed, 168, occupancy=True) as env:
            env.validate_layout(matrix)
            caps = env.resources()[32:96].reshape(2, 32).T
            free = caps - matrix.T @ needs
            for row in rng.permutation(np.flatnonzero(matrix.sum(1) == 3)):
                extra = np.flatnonzero((matrix[row] == 0) & (free >= needs[row]).all(1))
                if len(extra) < 2:
                    continue
                fixed, a, b = rng.permutation(np.flatnonzero(matrix[row]))
                nodes = [int(a), int(b), *rng.choice(extra, 2, replace=False).tolist()]
                case = dict(seed=seed, source=v["model"], update=v["update"], row=int(row),
                            fixed=int(fixed), nodes=nodes, packed=v["packed"])
                for pick in range(6):
                    env.validate_layout(layout(case, pick))
                seen.add(seed)
                plan.append(case)
                source[seed] = v
                break
    assert plan and len(plan) * 6 <= LIMIT
    return plan, source


def layout(case, pick):
    x = unpack(case["packed"])
    r = case["row"]
    before = x.sum(1)
    x[r, case["nodes"]] = 0
    i, j = PAIRS[pick]
    x[r, [case["nodes"][i], case["nodes"][j]]] = 1
    assert x[r, case["fixed"]] and np.array_equal(before, x.sum(1))
    if pick == 0:
        assert np.packbits(x).tobytes().hex() == case["packed"]
    return x


def run_one(dll, case, pick):
    with Environment(dll, case["seed"], 168, occupancy=True) as env:
        obs, valid = env.observe()
        assert valid == 0 and env.report().time == 0
        tag = stamp(obs, valid, env.resources())
        step = advance(env, Action(layout(case, pick), 0.), 0, (0, 0.))
        step.pop("lp")  # deterministic intervention, no policy draw
        step["stamp"] = tag
        return summarize(case["seed"], pick, [step], 1)


def verify(devices, version, write):
    start = time.monotonic()
    dll, cat, _ = devices
    laws = check_laws()
    groups, frequency = candidates(version)
    plan, source = prepare(dll, cat.stages[:, 6:8].astype(int), groups)
    folder = ROOT / "six-pairs"
    folder.mkdir(parents=True, exist_ok=False)
    version["audit"] = sha256(Path(__file__).read_bytes()).hexdigest()
    write(folder/"protocol.json", dict(version=version, archive=DIGEST, laws=laws, counts=frequency,
                                       plan=plan, pairs=PAIRS))
    calls, output = 0, {r["seed"]: [] for r in plan}
    meta = dict(state="running", cases=len(plan))

    def save():
        meta.update(reserved=calls, completed=sum(map(len, output.values())),
                    seconds=round(time.monotonic()-start, 2))
        write(folder/"status.json", meta)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for pick in range(6):
                for i in range(0, len(plan), 8):
                    batch = plan[i:i+8]
                    if (calls+len(batch) > LIMIT or time.monotonic()-start >= 1770 or
                            sum(p.stat().st_size for p in folder.iterdir()) > 290_000_000):
                        raise TimeoutError("audit limit")
                    calls += len(batch)
                    save()
                    jobs = [pool.submit(run_one, dll, r, pick) for r in batch]
                    for r, job in zip(batch, jobs):
                        seed, obs = r["seed"], job.result()
                        if pick == 0:
                            v = source[seed]
                            assert (v["pending"], v["reason"], v["arrivals"]) == (
                                obs["pending"], obs["reason"], obs["arrivals"])
                            np.testing.assert_allclose(v["delta"], obs["area"], rtol=1e-10, atol=1e-5)
                            np.testing.assert_allclose(v["reward"], reward(obs["area"], obs["reason"]),
                                                       rtol=1e-10)
                        output[seed].append(obs)
                        pairing([(seed, o["steps"]) for o in output[seed]])
                        write(folder/f"{seed}.json", output[seed])
                    save()
                    print(json.dumps(meta), flush=True)
        meta["state"] = "done"
    except BaseException as exc:
        meta.update(state="stopped", error=repr(exc))
        raise
    finally:
        save()
    print(json.dumps(meta))
