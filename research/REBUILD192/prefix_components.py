"""H5-512 offline audit of the two conditional alternatives in PREFIX_CROSS.

python -B -m research.REBUILD192.prefix_components --out components_h5_512
Only archived conditional pairs, never a changed whole policy or simulator run.
"""
import argparse
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import subprocess
import time

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch

from simulation.catalog192 import BUS, FIRST, M, draw, key
from training.agent192 import ContextActor
from . import ensemble_audit as ensemble, field_audit as field, prefix_cross as cross
from .paired_runs import digest, folder, read, require


RUN = "prefix_cross_h5_512"
REV = "ecc32b1ae720a04be7e4792516807524c42c1fc9"
WEIGHTS = "2ddd670385ab7bf5e278bb05f46216732d541e326cc8e937870e2ca18aa6b3c3"
PHYSICAL = ("cpu", "wire", "radio", "startup")
CONTEXT = ("fixed", "cpu", "wire")
ORDER = ("00", "01", "10", "11")
EPS = 1.e-9
SEED, DRAWS = 192964, 4096
SITES = tuple(range(36, 44))


def sha(p):
    return digest(p.read_bytes())


def verify():
    root = folder(RUN)
    meta, sources, report = [read(root/(k+".json")) for k in ("run", "sources", "summary")]
    require(meta["revision"] == REV and meta["argv"][1:] == [
        "study192", "crosscheck", "--source", "h5_exposure", "--at", "512", "--run", RUN,
        "--workers", "2"], "wrong experiment")
    require(sources["checkpoint"] == WEIGHTS and sources["folder"] == "h5_dev_36_512"
            and sources["label"] == "h5_exposure-512-base" and sources["sites"] == list(SITES)
            and report["cases"] == 340 and report["parents"] == 8, "wrong panel")
    for name, attr in (("prefix_cross.py", "script"), ("PREFIX_CROSS.md", "protocol")):
        raw = subprocess.check_output(["git", "--no-replace-objects", "cat-file", "blob",
                                       f"{REV}:research/REBUILD192/{name}"])
        require(digest(raw) == sha(Path(__file__).with_name(name)) == sources[attr], "source drift "+name)
    runs, _ = ensemble.training_sources()
    proof = ensemble.verify_version(runs, field.H5, meta)
    archive = folder(sources["folder"])
    parent = ensemble.validation_directory(archive, runs, 512)
    require(parent["provenance"] == sources["declared"], "original development panel changed")
    raw = (folder(field.H5)/"w00512.pt").read_bytes()
    require(digest(raw) == WEIGHTS, "frozen model changed")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(state["update"] == 512 and state["seed"] == 192941, "wrong checkpoint")
    field.state_fields(state, field.H5)
    actor = ContextActor().eval()
    actor.load_state_dict(state["actor"])
    table = state["response"]["table"].numpy()
    info = dict(source=sources, version=proof, manifest_sha256=sha(root/"run.json"),
                summary_sha256=sha(root/"summary.json"), script_sha256=sha(Path(__file__)))
    return root, archive, actor, table, info, report


def loads(s, x, rate, caps):
    """Independent dense evaluation of the frozen uniform-dispatch work proxy."""
    p = x/np.maximum(1, x.sum(1, keepdims=True))
    rho = rate.sum(0)
    loc = np.zeros((s.n, 8))
    np.add.at(loc, s.entry, rate)
    cpu = (rho[BUS, None]*s.work*p).sum(0)
    volume = np.zeros((s.n, s.n))
    for b, (start, stop) in enumerate(zip(FIRST[:-1], FIRST[1:])):
        volume += s.mb[start]*np.outer(loc[:, b], p[start])
        for j in range(start+1, stop):
            volume += rho[b]*s.mb[j]*np.outer(p[j-1], p[j])
        volume += s.mb[M+b]*np.outer(p[stop-1], loc[:, b])
    wire = volume.ravel() @ s.paths.reshape(s.n*s.n, -1)
    return cpu/caps[:s.n], wire/caps[s.n:s.n+s.edges]


def lookup(table, x):
    x = np.maximum(0., x)
    t = 512*x/(1+x)
    j = np.minimum(t.astype(int), 511)
    return (1-(t-j))*table[j]+(t-j)*table[j+1]


def dynamic(s, x, rate, caps, table, i, hosts, mask):
    """Recompute the candidate row by direct before/after assignment, no native sampler."""
    choices = np.flatnonzero(mask[i*s.n:(i+1)*s.n])
    require(set(hosts) <= set(choices) and not x[i, choices].any(), "illegal candidate")
    before = loads(s, x, rate, caps)
    scores = np.zeros((s.n, 2))
    for j in choices:
        placed = x.copy()
        placed[i, j] = 1
        after = loads(s, placed, rate, caps)
        for r in (0, 1):
            scores[j, r] = (lookup(table[r], after[r])-lookup(table[r], before[r])).sum()
    mean = scores[choices].mean(0)
    d = np.zeros((2, 11))
    d[:, 0] = np.log1p(x[i].sum())
    d[:, 1] = np.log1p(x[:, hosts].sum(0))
    d[:, 2] = np.log1p(x.sum()/M)
    d[:, 3:5] = scores[hosts]-mean
    d[:, 5:7] = mean
    if x[i].any():
        d[:, 7:] = d[:, 3:7]
    return d


def scores(b, c, d, lp):
    """Alternative minus original. The count part is fixed across matched contexts."""
    require(b.shape == (2,) and c.shape == (2, 11) and d.shape == (2, 2, 11)
            and lp.shape == (2, 2) and np.isfinite(lp).all() and (lp <= 0).all(), "bad logits")
    np.testing.assert_array_equal(d[0, :, :3], d[1, :, :3])
    logit = d[:, 1]*c[1]-d[:, 0]*c[0]
    parts = dict(base=np.full(2, b[1]-b[0]), counts=logit[:, :3].sum(1),
                 cpu=logit[:, 3::2].sum(1), wire=logit[:, 4::2].sum(1),
                 full=lp[:, 1]-lp[:, 0])
    parts["fixed"] = parts["base"]+parts["counts"]
    err = float(abs(parts["full"]-sum(parts[k] for k in CONTEXT)).max())
    require(err <= 1.e-7 and np.all(np.logaddexp.reduce(lp, axis=1) <= 1.e-10), "odds mismatch")
    return parts, err


def policy(s, z, actor, table, move, records, decision):
    hosts = [move.src, move.dst]
    cells = [move.row*s.n+j for j in hosts]
    require(cells == decision["conditional_candidates"] and move.k == decision["k"]
            and 0 <= decision["max_replay_error"] <= 1.e-7, "different targets")
    b, c = (a.numpy()[cells] for a in actor(torch.from_numpy(z["z"])))
    np.testing.assert_array_equal(b, z["b"])
    np.testing.assert_array_equal(c, z["c"])
    lp = z["pair_lp"]
    np.testing.assert_allclose(lp, z["logp"][:, move.k].reshape(2, 2), rtol=0, atol=1.e-7)
    between = []
    for j, label in enumerate(ORDER):
        seq, x, p = records[label]
        np.testing.assert_array_equal(seq, z["paths"][j])
        np.testing.assert_array_equal(x, z["x"][j])
        load = np.concatenate(loads(s, x, z["rates"], z["caps"][0]))
        np.testing.assert_allclose(load, z["load"][j], rtol=1.e-11, atol=1.e-12)
        if label[1] == "0":
            between.append(dynamic(s, p, z["rates"], z["caps"][0], table, move.row, hosts, z["mask"][j//2]))
    err = float(abs(np.stack(between)-z["d"]).max())
    require(err < 1.e-9, "dynamic response mismatch")
    logit, lp_error = scores(b, c, z["d"], lp)
    for k, name in (("fixed", "constant"), ("cpu", "cpu"), ("wire", "wire"), ("full", "log_odds")):
        np.testing.assert_allclose(logit[k], decision[name], atol=1.e-10, rtol=1.e-12)
    pair_mass = np.logaddexp.reduce(lp, axis=1)
    np.testing.assert_allclose(pair_mass, decision["pair_log_mass"], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(z["logp"][::2, :move.k].sum(1), decision["prefix_logp"], atol=1.e-10)
    return logit, pair_mass, dict(dynamic=err, log_odds=lp_error)


def costs(s, z, ledger, parent, t):
    n = ledger["requests"]
    require(n == z["history"].sum() > 0, "bad new request inventory")
    begin = 8*t
    np.testing.assert_array_equal(z["history"], parent["history"][begin:begin+8])
    np.testing.assert_array_equal(z["rates"], parent["rates"][t])
    np.testing.assert_array_equal(z["previous"], parent["x"][t-1])
    np.testing.assert_array_equal(z["x"][0], parent["x"][t])
    np.testing.assert_array_equal(z["frames"][0, :-1], parent["frames"][begin:begin+7])
    np.testing.assert_array_equal(z["caps"].sum(0)*900, parent["offered"][t, 2])
    require(ledger["entry_backlog"] == parent["frames"][begin-1, 4], "bad entry")
    prior = parent["frames"][:begin, 3].sum()
    requests = int(parent["history"][:begin+8].sum())
    exp = z["exposure"]
    costs = dict(cpu=exp[:, :s.n].sum(1), wire=exp[:, s.n:s.n+s.edges].sum(1),
                 radio=exp[:, s.n+s.edges:-1].sum(1), startup=exp[:, -1], total=exp.sum(1))
    require(set(ledger["branches"]) == set(ORDER) and (exp >= 0).all(), "bad cost components")
    tags, drains = set(), []
    for j, label in enumerate(ORDER):
        frames = z["frames"][j]
        r = ledger["branches"][label]
        full = r["whole_prefix"]
        tags.add(full["hash"])
        require(full["requests"] == z["hist"][j].sum() == requests and frames[-1, 23] == 0
                and r["backlog"] == frames[:, 4].max() and r["peak"] == frames[:, 5].max(),
                "physical inventory mismatch")
        np.testing.assert_array_equal(z["history"].sum((1, 2)), frames[:, 0])
        np.testing.assert_allclose([r[k] for k in PHYSICAL]+[r["area"]],
                                   [v[j] for v in costs.values()], rtol=1.e-12, atol=1.e-9)
        np.testing.assert_allclose([frames[:, 3].sum(), sum(costs[k][j] for k in PHYSICAL)],
                                   r["area"], atol=1.e-6, rtol=2.e-8)
        np.testing.assert_allclose([prior+r["area"], *frames[-1, 20:23]],
                                   full["total"], rtol=2.e-8, atol=1.e-6)
        drains.append(frames[-1, 19]-7200*(t+1))
        require(drains[-1] == r["drain_s"] >= 0, "bad drain")
    require(len(tags) == 1 and ledger["max_drain_s"] == max(drains)
            and ledger["max_backlog"] == z["frames"][:, :, 4].max(), "bad external stream or subset")
    g = {k: (v[::2]-v[1::2])/n for k, v in costs.items()}
    np.testing.assert_allclose(g["total"], ledger["comparison"]["gain_s"], rtol=0., atol=1.e-10)
    np.testing.assert_allclose(sum(g[k] for k in PHYSICAL), g["total"], rtol=1.e-10, atol=1.e-10)
    return costs, g


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def counterfactual(logit, gain):
    """Expected regret of choosing only between the two fixed, already scored completions."""
    full = logit["full"]
    q = dict(full=sigmoid(full))
    for k in (*CONTEXT, "base", "counts"):
        q["without_"+k] = sigmoid(full-logit[k])
    q.update(fixed_only=sigmoid(logit["fixed"]), equal=np.full(2, .5),
             pooled=np.full(2, q["full"].mean()))
    g = gain["total"]
    result = {}
    for k, p in q.items():
        regret = np.maximum(g, 0)-p*g
        require(np.all(regret >= -1.e-12), "negative regret")
        gap = (q["full"]-p)*g
        by_cost = {part: (q["full"]-p)*gain[part] for part in PHYSICAL}
        np.testing.assert_allclose(gap, sum(by_cost.values()), atol=1.e-10, rtol=1.e-10)
        np.testing.assert_allclose(regret-result.get("full", {"regret_s": regret})["regret_s"], gap,
                                   atol=1.e-11, rtol=1.e-10)
        result[k] = dict(q=p, regret_s=regret, regret_increase_s=gap, increase_by_cost_s=by_cost)
    matched = .25*(q["full"][1]-q["full"][0])*(g[1]-g[0])
    np.testing.assert_allclose(result["pooled"]["regret_increase_s"].mean(), matched, atol=1.e-12)
    return result


def case(root, stem, s, parent, table, actor, inventory):
    files = [root/(stem+suffix) for suffix in (".json", "_plan.json", ".npz")]
    ledger, plan = (read(f) for f in files[:2])
    with np.load(files[2], allow_pickle=False) as data:
        z = dict(data)
    t = inventory["step"]
    seed = key("audit", s.index, ("prefix_cross", field.H5, 512, t))
    require(all(r["system"] == s.index and r["step"] == t for r in (plan, ledger))
            and plan["labels"] == list(ORDER) and plan["seed"] == seed
            and plan["selection"] == ledger["move"] and plan["decision"] == ledger["decision"]
            and all(np.isfinite(a).all() for a in z.values()), "invalid plan or archive "+stem)
    need = np.stack([s.ram, s.disk], axis=1).astype(np.int64)
    start = int(parent["count"][:t].sum())
    sl = slice(start, start+int(parent["count"][t]))
    np.testing.assert_array_equal(z["paths"][0], parent["paths"][sl])
    np.testing.assert_array_equal(z["logp"][0], parent["logp"][sl])
    args = (z["x"][0], z["paths"][0], z["pins"], need[:M], need[M:])
    moves, stats = cross.options(*args, cross.bundles(need[:M]))
    require(stats == plan["inventory"] and inventory == dict(step=t, **stats), "selection inventory")
    move = moves[int(np.random.default_rng(seed).integers(len(moves)))]
    require(json.loads(json.dumps(asdict(move))) == plan["selection"], "preselection mismatch")
    records = cross.paths(*args, move)
    parts, mass, errors = policy(s, z, actor, table, move, records, ledger["decision"])
    area, gain = costs(s, z, ledger, parent, t)
    effect = counterfactual(parts, gain)
    cmp = ledger["comparison"]
    np.testing.assert_allclose(effect["full"]["q"], cmp["conditional_alt"], atol=1.e-12)
    np.testing.assert_allclose(effect["pooled"]["regret_increase_s"].mean(), cmp["matched_s"], atol=1.e-12)
    np.testing.assert_allclose(gain["total"][1]-gain["total"][0], cmp["interaction_s"], atol=1.e-11)
    peak = max(ledger["entry_backlog"], ledger["max_backlog"])
    return dict(stem=stem, system=s.index, step=t, requests=ledger["requests"], move=asdict(move),
                files={f.name: sha(f) for f in files}, error=errors, peak=peak, drain_s=ledger["max_drain_s"],
                strict=peak <= 20, stable=peak <= 10000 and ledger["max_drain_s"] <= 900,
                prefix_logp=ledger["decision"]["prefix_logp"], pair_log_mass=mass, area=area,
                gain_s=gain, interaction_s={k: v[1]-v[0] for k, v in gain.items()},
                log_odds=parts, shift={k: v[1]-v[0] for k, v in parts.items()}, alternatives=effect)


def collect(root, archive, actor, table):
    result, sites = [], {}
    for i in SITES:
        site = read(root/f"site_{i}.json")
        source = read(root/f"site_{i}_source.json")
        file = archive/f"{i}_h5_exposure-512-base_0.npz"
        require(site["system"] == source["index"] == i and source["archive"] == file.name
                and source["archive_sha"] == sha(file)
                and source["system_sha"] == sha(archive/f"{i}.json")
                and [x["step"] for x in site["inventory"]] == list(range(1, 336)), "wrong site")
        with np.load(file, allow_pickle=False) as f:
            parent = {k: f[k] for k in ("count", "frames", "rates", "paths", "logp", "x", "history", "offered")}
        selected = [q for q in site["inventory"] if q["unpinned"]]
        require(len(selected) == site["summary"]["cases"], "screened sample mismatch")
        s = draw("dev", i)  # only the fixed catalog, routing and capacities, no event stream
        for inventory in selected:
            stem = f"{i}_{inventory['step']:03d}"
            result.append(case(root, stem, s, parent, table, actor, inventory))
        sites[i] = dict(cases=len(selected), source=source, inventory_sha256=sha(root/f"site_{i}.json"))
    require(len(result) == 340 and {p.stem for p in root.glob("*.npz")} == {r["stem"] for r in result},
            "missing or extra branches")
    return result, sites


def sign(x):
    return (x > EPS).astype(int)-(x < -EPS).astype(int)


class Cluster:
    """Whole-system resampling, retaining both contexts and each observation's weight."""
    def __init__(self, site):
        self.sites, self.ids = np.unique(site, return_inverse=True)
        n = len(self.sites)
        require(n > 0, "empty cluster")
        self.indices = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))

    def average(self, values, weights, sensitivity=False):
        values, weights = np.broadcast_arrays(values, weights)
        require(len(values) == len(self.ids) and np.isfinite(values).all()
                and (weights >= 0).all(), "cluster inputs")
        x, n = (np.bincount(self.ids, weights=a.reshape(len(a), -1).sum(1))
                for a in (values*weights, weights))
        if not n.sum():
            return dict(mean=None, paired_95=None)
        numer, denom = (a[self.indices].sum(1) for a in (x, n))
        ok = denom > 0
        ci = np.quantile(numer[ok]/denom[ok], [.025, .975]) if (n > 0).sum() > 1 else None
        result = dict(mean=x.sum()/n.sum(), paired_95=ci, empty_resamples=int((~ok).sum()))
        if sensitivity:
            result["by_site"] = {int(i): a/b if b else None for i, a, b in zip(self.sites, x, n)}
            result["leave_one_site_out"] = {int(i): (x.sum()-a)/(n.sum()-b) if b < n.sum() else None
                                             for i, a, b in zip(self.sites, x, n)}
        return result


def magnitude(cluster, v, weight):
    return dict(signed=cluster.average(v, weight), absolute=cluster.average(abs(v), weight),
                equal_case_absolute=cluster.average(abs(v), 1.),
                abs_median_p90_max=np.quantile(abs(v), [.5, .9, 1.]))


def alignment(cluster, score, gain, weight):
    s, g = sign(score), sign(gain)
    product = s*g
    return dict(same=int((product > 0).sum()), opposite=int((product < 0).sum()),
                ties=int((product == 0).sum()), zero_logit=int((s == 0).sum()),
                zero_physical=int((g == 0).sum()),
                agreement_nonzero=cluster.average(product > 0, product != 0),
                signed_advantage_s=cluster.average(s*gain, weight))


def top(stems, contributions, count=5):
    order = np.argsort(-np.abs(contributions), kind="stable")
    return [dict(stem=stems[i], signed_s=contributions[i]) for i in order[:count]]


def summarize(rows):
    cluster = Cluster([r["system"] for r in rows])
    stems = [r["stem"] for r in rows]
    n = np.array([r["requests"] for r in rows])
    w = n[:, None]
    collect_key = lambda attr: {k: np.array([r[attr][k] for r in rows]) for k in rows[0][attr]}
    g, l = collect_key("gain_s"), collect_key("log_odds")
    interaction, shift = collect_key("interaction_s"), collect_key("shift")
    result = dict(cases=len(rows), systems=len(cluster.sites), conditional_pairs=2*len(rows),
                  new_requests=int(n.sum()), median_pair_mass=np.median(np.exp([r["pair_log_mass"] for r in rows])),
                  median_prefix_logp=np.median([r["prefix_logp"] for r in rows], axis=0),
                  gain_s={k: magnitude(cluster, v, w) for k, v in g.items()},
                  interaction_s={k: magnitude(cluster, v, n) for k, v in interaction.items()},
                  log_odds={k: magnitude(cluster, v, w) for k, v in l.items()},
                  log_odds_shift={k: magnitude(cluster, v, n) for k, v in shift.items()})
    result["alignment"] = {k: {part: alignment(cluster, v, g[part], w)
                               for part in g} for k, v in l.items()}
    result["shift_alignment"] = {k: {part: alignment(cluster, v, interaction[part], n)
                                     for part in interaction} for k, v in shift.items()}
    rev = np.prod(sign(g["total"]), axis=1) < 0
    result["reversals"] = int(rev.sum())
    result["largest_abs_interaction"] = top(stems, interaction["total"]*n/n.sum())
    result["alternatives"] = {}
    for k in rows[0]["alternatives"]:
        cases = [r["alternatives"][k] for r in rows]
        q, regret, gap = (np.stack([r[a] for r in cases]) for a in ("q", "regret_s", "regret_increase_s"))
        signed = gap.mean(1)*n
        j = np.argmax(abs(signed))
        q0 = np.stack([r["alternatives"]["full"]["q"] for r in rows])
        effect = {part: cluster.average(np.stack([r["increase_by_cost_s"][part] for r in cases]), w)
                  for part in PHYSICAL}
        improvements = np.prod(sign(g["total"])*sign(q-.5) == 1, axis=1)
        result["alternatives"][k] = dict(
            regret_s=cluster.average(regret, w), equal_case_regret_s=cluster.average(regret, 1.),
            increase_s=cluster.average(gap, w, sensitivity=True), equal_case_increase_s=cluster.average(gap, 1.),
            increase_by_cost_s=effect, mean_abs_probability_change=cluster.average(abs(q0-q), w),
            original_context_increase_s=cluster.average(gap[:, 0], n),
            swapped_context_increase_s=cluster.average(gap[:, 1], n),
            reversed_both_correct=int((rev & improvements.astype(bool)).sum()),
            largest_abs_contributions=top(stems, signed/n.sum()),
            omitted_largest=dict(stem=stems[j], increase_s=(signed.sum()-signed[j])/(n.sum()-n[j])
                                 if n.sum() > n[j] else None))
    return result


def verify_summary(actual, expected):
    a = actual["shift_alignment"]["full"]["total"]
    require((actual["cases"], actual["systems"], actual["new_requests"], actual["reversals"]) ==
            (expected["cases"], expected["systems"], expected["new_requests"], expected["reversals"])
            and [a[k] for k in ("same", "opposite", "ties")] ==
            [expected["direction"][k] for k in ("positive", "negative", "tied")]
            and actual["alternatives"]["full"]["reversed_both_correct"] == expected["reversed_both_correct"],
            "case count or sign disagreement")
    pooled = actual["alternatives"]["pooled"]["increase_s"]
    np.testing.assert_allclose(pooled["mean"], expected["matched_s"], rtol=1.e-10, atol=1.e-13)
    if "matched_s_paired95" in expected:
        np.testing.assert_allclose(pooled["paired_95"], expected["matched_s_paired95"], atol=1.e-13)


@torch.inference_mode()
def audit():
    start = time.perf_counter()
    root, archive, actor, table, info, original = verify()
    rows, sites = collect(root, archive, actor, table)
    sample = dict(all=rows, common_stable=[r for r in rows if r["stable"]],
                  common_le20=[r for r in rows if r["strict"]])
    groups = {k: summarize(v) for k, v in sample.items()}
    for k, summary in groups.items():
        verify_summary(summary, original if k == "all" else original[k])
    exceptions = [dict(stem=r["stem"], peak=r["peak"], drain_s=r["drain_s"],
                       area_per_new_request_s=r["area"]["total"]/r["requests"],
                       gain_s=r["gain_s"]["total"]) for r in rows if not r["stable"]]
    report = dict(status="conditional_diagnostic_only", source=info, sites=sites, groups=groups,
                  tolerance=EPS, system_draws=DRAWS, bootstrap_seed=SEED, unstable=exceptions,
                  maxima={k: max(r["error"][k] for r in rows) for k in ("dynamic", "log_odds")},
                  wall_before_export_s=time.perf_counter()-start, notes=[
        "Frozen H5 512 on 8 dev systems, selected for a feasible two-bundle prefix exchange and two legal hosts.",
        "Each row retains all four measured physical branches. Labels order 00 01 10 11. First bit swaps the prefix.",
        "Physical g = (original area - alternate area) / new arrivals. Old backlog after the branch is included.",
        "L = log odds of alternate over original. Fixed = base b difference plus the three count-score terms.",
        "CPU and wire are signed policy contributions, not physical costs. Both include row means and coverage gates.",
        "Shift and interaction = swapped context minus original. Alignment zeros use 1e-9.",
        "q = sigmoid(L). Conditional regret = max(g,0)-q*g. Increase = (q_full-q_variant)*g.",
        "Positive increase means removal raises regret. Cost components add within a removal, not across removals.",
        "Pooled uses the same mean conditional q across contexts. It matches the original matched_s estimator.",
        "Means weight each case by new arrivals and each context by half unless equal_case is specified.",
        "Conditional comparisons depend on both hosts, the chosen prefix, fixed common suffix and one physical future.",
        "Removing score terms here never resamples a deployment. These are not gains under an independent policy.",
        "Bootstrap resamples systems with both contexts and all their steps. Intervals are exploratory and pointwise.",
        "The strict and stable subsets condition on all four observed outcomes. Primary results keep all cases."])
    return report, rows


def encode(item):
    return json.dumps(item, allow_nan=False, indent=None,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    out = folder(args.out)
    require(not out.exists(), "new output directory required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report, rows = audit()
    raw = "".join(encode(r)+"\n" for r in rows).encode()
    report["cases_sha256"] = digest(raw)
    summary = json.dumps(json.loads(encode(report)), indent=2, allow_nan=False)
    out.mkdir()
    (out/"cases.jsonl").write_bytes(raw)
    (out/"report.json").write_text(summary, encoding="utf8")
    for name, r in report["groups"].items():
        print(name, r["cases"], "conditional regret increase in ms",
              {k: round(v["increase_s"]["mean"]*1.e3, 7) for k, v in r["alternatives"].items()})


if __name__ == "__main__":
    main()
