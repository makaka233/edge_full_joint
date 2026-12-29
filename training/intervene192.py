"""Preselected, paired physical interventions on a fixed deployment.

Every arm starts empty and keeps its selected X for the entire supplied
horizon. This is a physical comparison, not a policy or a training signal.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from simulation.catalog192 import M, draw, key
from simulation.world192 import World, revision


def _exchanges(x, need, room):
    """Enumerate distinct two-node swaps, including exact bundle collisions."""
    occupied = [set(map(int, np.flatnonzero(col))) for col in x.T]
    position = []
    for u, v in combinations(range(len(occupied)), 2):
        for a in sorted(occupied[u] - occupied[v]):
            for b in sorted(occupied[v] - occupied[u]):
                delta = need[b] - need[a]
                if (delta <= room[u]).all() and (-delta <= room[v]).all():
                    position.append((u, (a,), v, (b,)))

    # Each exchanged bundle must be absent on the receiving node.
    # No subset size cap; the catalog and tenancy bound node occupancy.
    by_cost = defaultdict(list)
    for u, stages in enumerate(occupied):
        for k in range(1, len(stages) + 1):
            for group in combinations(sorted(stages), k):
                cost = tuple(need[list(group)].sum(axis=0))
                by_cost[cost].append((u, group))
    equal_size, unequal_size = [], []
    for choices in by_cost.values():
        for (u, a), (v, b) in combinations(choices, 2):
            if u == v or not occupied[v].isdisjoint(a) or not occupied[u].isdisjoint(b):
                continue
            pool = equal_size if len(a) == len(b) else unequal_size
            pool.append((u, a, v, b))
    return position, equal_size, unequal_size


def _migrate(x, move):
    stage, src, dst = move
    y = x.copy()
    y[stage, src], y[stage, dst] = 0, 1
    return y


def _swap(x, move):
    u, a, v, b = move
    y = x.copy()
    rows = list(a + b)
    y[rows, u], y[rows, v] = x[rows, v], x[rows, u]
    return y


def _swap_grid(x, position, gen, arms, plan):
    # physics 300..347. Freeze both moves before any physical response.
    # Uniform first move among those with partners, then uniform partner.
    # Joint probabilities over pairs need not be equal. No fallback or
    # redrawing a system if no two compatible swaps exist.
    plan["joint"] = dict(kind="swap_joint", swaps=len(position), selected=None)
    def describe(move):
        u, a, v, b = move
        return dict(u=u, u_to_v=a, v=v, v_to_u=b)

    for k in gen.permutation(len(position)):
        a = position[k]
        u, (i,), v, (j,) = a
        peers = [b for b in position if b[0] not in (u, v) and b[2] not in (u, v)
                 and b[1][0] not in (i, j) and b[3][0] not in (i, j)]
        if not peers:
            continue
        b = peers[int(gen.integers(len(peers)))]
        plan["joint"]["selected"] = dict(A=describe(a), B=describe(b), partners=len(peers))
        arms["A"], arms["B"] = _swap(x, a), _swap(x, b)
        arms["AB"] = _swap(arms["A"], b)
        np.testing.assert_array_equal(arms["AB"], _swap(arms["B"], a))
        for label in ("A", "B", "AB"):
            np.testing.assert_array_equal(arms[label].sum(0), x.sum(0))
        return


def preselect(s, x, swap_joint=False):
    """Return all matrices and selection metadata before generating arrivals."""
    x = np.asarray(x)
    if x.shape != (M, s.n) or not np.isin(x, (0, 1)).all():
        raise ValueError("deployment must be binary and stage-major")
    x = x.astype(np.int64)
    resources = np.column_stack((s.ram, s.disk)).astype(np.int64)
    need, cap = resources[:M], resources[M:]
    room = cap - x.T @ need
    counts = x.sum(axis=1)
    if (room < 0).any() or (counts == 0).any():
        raise ValueError("initial deployment violates capacity or coverage")

    def rng(label):
        return np.random.default_rng(key(s.split, s.index, ("intervention", label)))

    arms, plan = {"base": x}, {}
    position, equal, unequal = _exchanges(x, need, room)
    for label, pool in (("position", position), ("identity", equal or unequal)):
        plan[label] = {"eligible": len(pool), "selected": None}
        if label == "identity":
            plan[label].update(same_node_counts=len(equal), changed_node_counts=len(unequal))
        if not pool:
            continue
        # Prefer same-size identity swaps. In either stratum RAM and SSD
        # are held exactly fixed at every node, as are global stage counts.
        u, a, v, b = pool[int(rng(label).integers(len(pool)))]
        arms[label] = _swap(x, (u, a, v, b))
        plan[label]["selected"] = dict(u=u, u_to_v=a, v=v, v_to_u=b,
                                       same_node_counts=len(a) == len(b))

    # Choose one sign uniformly among available signs, then one legal cell.
    add = (x == 0) & (need[:, None] <= room[None]).all(axis=2)
    remove = (x == 1) & (counts[:, None] > 1)
    signs = [d for d, allowed in ((1, add), (-1, remove)) if allowed.any()]
    plan["count"] = dict(add=int(add.sum()), remove=int(remove.sum()), selected=None)
    if signs:
        gen = rng("count")
        d = int(gen.choice(signs))
        options = np.argwhere(add if d > 0 else remove)
        i, j = map(int, options[gen.integers(len(options))])
        arms["count"] = x.copy()
        arms["count"][i, j] += d
        plan["count"]["selected"] = dict(stage=i, node=j, change=d)

    # Distinct stages and four distinct endpoints prevent direct physical
    # infeasibility between the two moves. They can still share traffic,
    # links, other replicas and scheduling consequences in the simulator.
    if swap_joint:
        _swap_grid(x, position, rng("swap_joint"), arms, plan)
    else:
        moves = [(i, int(u), int(v)) for i in range(M)
                 for u in np.flatnonzero(x[i]) for v in np.flatnonzero(add[i])]
        plan["joint"] = dict(migrations=len(moves), selected=None)
        gen = rng("joint")
        for k in gen.permutation(len(moves)):
            a = moves[k]
            compatible = [b for b in moves if b[0] != a[0]
                          and b[1] not in a[1:] and b[2] not in a[1:]]
            if not compatible:
                continue
            b = compatible[int(gen.integers(len(compatible)))]
            plan["joint"]["selected"] = dict(A=a, B=b, partners=len(compatible))
            arms["A"], arms["B"] = _migrate(x, a), _migrate(x, b)
            arms["AB"] = _migrate(arms["A"], b)
            np.testing.assert_array_equal(arms["AB"], _migrate(arms["B"], a))
            break

    for label, y in arms.items():
        if not np.isin(y, (0, 1)).all() or (y.sum(1) == 0).any() or (y.T @ need > cap).any():
            raise ArithmeticError(f"illegal {label} intervention")
        if label != "count":
            np.testing.assert_array_equal(y.sum(1), counts)
        if label == "identity":
            np.testing.assert_array_equal(y.T @ need, x.T @ need)
        if label != "base" and np.array_equal(x, y):
            raise ArithmeticError(f"empty {label} intervention")
    return {name: y.astype(np.uint8) for name, y in arms.items()}, plan


def run(index: int, x: np.ndarray, windows: int, out: Path, swap_joint=False):
    """Run all available comparisons, including overload, with natural drain."""
    if windows < 1:
        raise ValueError("empty horizon")
    s = draw("physics", index)
    arms, plan = preselect(s, x, swap_joint=swap_joint)
    tape = s.exogenous(windows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"interventions_{index}.json"
    records = {name: {"x": action.tolist()} for name, action in arms.items()}
    result = dict(split=s.split, index=index, windows=windows, n=s.n, revision=revision(),
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  dispatch=0, initial="empty", deployment="fixed", unit="seconds",
                  tape_sha256=[sha256(a).hexdigest() for a in tape],
                  plan=plan, arms=records, complete=False)
    reference = None
    try:
        for name, action in arms.items():
            with World(s, windows, dispatch=0, tape=tape) as w:
                w.advance(action, windows)
                summary = w.summary()
                history = sha256(w.history).hexdigest()
                stream = (summary["requests"], summary["hash"], history)
                if reference is None:
                    reference = stream
                bins = np.flatnonzero(w.hist)
                records[name].update(summary=summary, history_sha256=history,
                                     windows=w.out.tolist(), resources=w.resources_sum.tolist(),
                                     pairs=w.pairs_sum.tolist(),
                                     histogram=[bins.tolist(), w.hist[bins].tolist()])
                if stream != reference or w.out[-1, 23] != 0:
                    raise ArithmeticError(f"stream or settlement mismatch in {name}")
        costs = {k: float(v["summary"]["delay"]) for k, v in records.items()}
        result["delay_minus_base"] = {k: v - costs["base"] for k, v in costs.items()}
        if "AB" in costs:
            d = result["delay_minus_base"]
            result["joint_delay"] = dict(A_given_B=d["AB"] - d["B"],
                                         B_given_A=d["AB"] - d["A"],
                                         interaction=d["AB"] - d["A"] - d["B"])
        result["complete"] = True
    finally:
        path.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    return result
