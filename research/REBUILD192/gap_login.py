"""H7 paired development ledgers and fixed-dispatch floors. No simulator or compilation.

python -B -m research.REBUILD192.gap_login
Optional --out NAME saves the full audit in a new results subdirectory.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from simulation.catalog192 import BUS, draw, key, provision
from .paired_runs import folder, inspect, percentile, read, require, TAIL


ROOT = Path(__file__).resolve().parents[2]
FRONT = folder("frontier_a")/"evidence_jfpi7lol"
PANELS = {0: (12, 12), 24: (12, 12), 36: (8, 336)}
UPDATES = (512, 1000, 1536)
FLOORS = ("peak_any", "frame_any", "frame_D_uniform_S")
CHECKPOINTS = {
    512: "4b4a2a5fa298d3d67cae49764e03516727c3706c7ba2a7cb5ab882b40e893dee",
    1000: "751716187952f7ea31468ecc0b1883922e20585411e398beb1e711f091457ff2",
    1536: "7c47d2a308c626f6ee26e502c5f30e59081616dea39ab62e35ba63fc4373ee7b"}
# SHA256 of concatenated SHA256 digests, in the file order in panel().
PANELS_SHA = {
    512: ("a9eff78938189aafe095db68386117d42ed1f5fb9565f85138e5521bf4296360",
          "6f6e363bd549ce1965995152ac5943ba991aba1d5dc59bf0a739d52d330a8c4e",
          "75197b5909d6e4247a8212f9071bbd12b5c05d889706e58e037017cb29c58126"),
    1000: ("ab82cff8cf0c397869e126198186db56e83936a552161062e33d3c8fc367ecf0",
           "9beced92b95a1a5a52ee02c9b9725a16138ed31740e57d9ae158767540475bd4",
           "10494c88eff2dd091ee190b29d6c08b37c3dd278927cc7f215db8ca773c79628"),
    1536: ("4022ca55bdeaefa616bd8585560f144f027d75bb135c56b87a97a3bceab146e5",
           "3ebdb8eeffe0ad686bee1f24a82b3935778992ae10bb4210d036d7f27ca7c029",
           "c3a1c6a449e7533b361a3c9a9b4febe821c60185c281086c21d21f9bbb900bbd")}
FRONT_SHA = "83af67b9c091eb10b3e0d1b4fd81f86dde8b3d5ca7481364d4f897520548fd91"
TRAIN_SHA = "f3ccc10323fb3d80dd6b3446d21343442a98f66acd134245925316dcf5ad5cee"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    require(sha(FRONT/"summary.json") == FRONT_SHA and sha(folder("h7_login")/"run.json") == TRAIN_SHA,
            "frozen archive changed")
    overview, run, train = read(FRONT/"summary.json"), read(FRONT/"run.json"), read(folder("h7_login")/"run.json")
    for name, h in overview["evidence"].items():
        require(sha(FRONT/name) == h, "changed bound evidence "+name)
    for name, h in run["source_sha"].items():
        require(sha(ROOT/name) == h, "changed source "+name)
    require(tuple(run["columns"][:3]) == FLOORS, "wrong bound type")
    for m in overview["archives"]:
        original = folder(m["run"])
        for name, h in m["sha"].items():
            require(sha(original/name) == h, "changed frontier panel")
        meta = read(original/"run.json")
        require(meta["dll"] == train["dll"] and
                all(train["hashes"].get(k) == h for k, h in meta["hashes"].items()),
                "different physics or uniform dispatch")
    for u, h in CHECKPOINTS.items():
        require(sha(folder("h7_login")/f"w{u:05d}.pt") == h, "changed H7 checkpoint")
    return train


def panel(first, u, train):
    count, steps = PANELS[first]
    indices = range(first, first+count)
    dest = folder(f"h7_dev_{first}_{u}")
    label = f"h7_login-{u}-base"
    files = ["run.json", "sources.json", "summary.json"]
    files.extend(f"{i}.json" for i in indices)
    files.extend(f"{i}_{label}_0.npz" for i in indices)
    digest = sha256(b"".join(sha256((dest/k).read_bytes()).digest() for k in files)).hexdigest()
    require(digest == PANELS_SHA[u][list(PANELS).index(first)], "H7 panel changed")
    meta, snapshots = read(dest/"run.json"), read(dest/"sources.json")
    require(meta["dll"] == train["dll"] and not meta.get("world_dll")
            and all(meta["hashes"].get(k) == v for k, v in train["hashes"].items())
            and meta["argv"][1:4] == ["study192", "admission", "validate"]
            and snapshots[label] == CHECKPOINTS[u], "wrong H7 evaluation")
    rows = {}
    for i in indices:
        r, = read(dest/f"{i}.json")[label]
        require((r["split"], r["index"], r["steps"], r["seed"], r["arm"], r["observations"]) ==
                ("dev", i, steps, key("dev", i, "eval"), 0, 2*u), "wrong key or horizon")
        rows[i] = r, dest/f"{i}_{label}_0.npz"
    summary = read(dest/"summary.json")["results"][label]
    require(summary["requests"] == sum(r["requests"] for r, _ in rows.values())
            and summary["cases"] == count, "panel inventory")
    np.testing.assert_allclose(sum(r["total"] for r, _ in rows.values())/summary["requests"],
                               summary["delay"], rtol=1.e-12)
    return rows, meta["revision"]


def frontier(first, i):
    """Bind the bounds to the original H6 tape, then reconstruct only exogenous arrays."""
    _, steps = PANELS[first]
    b = read(FRONT/f"{i}.json")
    h6 = folder(f"h6_dev_{first}_512")
    for filename, digest in b["file_sha"].items():
        require(sha(h6/filename) == digest, "H6 tape changed")
    r, = read(h6/f"{i}.json")["h6_joint-512-base"]
    require((b["index"], b["steps"], b["arrival_digest"], b["requests"]) ==
            (i, steps, r["hash"], r["requests"]), "bound stream mismatch")
    with np.load(h6/f"{i}_h6_joint-512-base_0.npz", allow_pickle=False) as z:
        history, radio = z["history"], z["resources"][-32:, 1]
        capacity = z["offered"][:, 2]
    s = provision(draw("dev", i))
    cdf, caps = s.exogenous(steps*8)
    for name, x in (("cdf", cdf), ("caps", caps)):
        require(sha256(x.tobytes()).hexdigest() == b["generated_sha"][name], name+" changed")
    np.testing.assert_array_equal(capacity, caps.reshape(steps, 8, -1).sum(1)*900.)
    path = FRONT/f"{i}.npy"
    require(sha(path) == b["step_sha"], "bound arrays changed")
    by_step = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(by_step[:, 5], history.reshape(steps, -1).sum(1))
    bounds = by_step[:, :3].sum(0)
    np.testing.assert_allclose(bounds, [b["bound_totals"][k] for k in FLOORS], rtol=1.e-11)
    # Every AP must serve all uplink and downlink work, regardless of D or S.
    mandatory = (radio/caps[:, -32:].max(0)).sum()
    require(0 < mandatory <= bounds[0] <= bounds[1] <= bounds[2], "inverted lower bounds")
    return dict(index=i, hash=r["hash"], requests=r["requests"], history=history, radio=radio,
                capacity=capacity, caps=caps, system=s, bounds=np.r_[mandatory, bounds])


def ledger(r, path, ref):
    require((r["index"], r["hash"], r["requests"], r["nodes"]) ==
            (ref["index"], ref["hash"], ref["requests"], ref["system"].n), "different arrival stream")
    hist, _ = inspect(r, path)
    with np.load(path, allow_pickle=False) as z:
        x = {k: z[k] for k in ("frames", "history", "exposure", "offered", "resources",
                               "rates", "measured", "load", "x")}
    np.testing.assert_array_equal(x["history"], ref["history"], strict=True)
    np.testing.assert_array_equal(x["offered"][:, 2], ref["capacity"])
    np.testing.assert_allclose(x["resources"][-32:, 1], ref["radio"], rtol=1.e-9, atol=1.e-9)
    f, v, n = x["frames"], x["exposure"], r["nodes"]
    np.testing.assert_array_equal(f[:, 23], np.cumsum(f[:, 0]-f[:, 1]))
    require(f[-1, 23] == 0 and r["total"] >= ref["bounds"][-1]*(1-1.e-9), "bad final ledger")
    np.testing.assert_allclose(f[-1, 20:23], r["total"], rtol=1.e-8)
    np.testing.assert_allclose(v.sum(1), f[:, 3].reshape(-1, 8).sum(1), rtol=2.e-8, atol=1.e-7)
    components = np.column_stack((v[:, :n].sum(1), v[:, n:-33].sum(1), v[:, -33:-1].sum(1), v[:, -1]))
    np.testing.assert_allclose(components.sum(0)/r["requests"], [*r["cpu_wire_radio"], r["startup"]],
                               atol=1.e-8, rtol=2.e-8)
    np.testing.assert_allclose(components.sum(), r["total"], rtol=1.e-8)
    require(np.flatnonzero(hist)[-1] == int(np.floor((np.log2(r["maximum"])+24)*512)),
            "maximum outside final occupied histogram bin")
    return dict(index=r["index"], hash=r["hash"], requests=r["requests"], total=r["total"],
                maximum=r["maximum"], peak=r["backlog"], tail_s=r["elapsed_physical"]-7200*r["steps"],
                components=np.stack((components[0], components[1:].sum(0))), hist=hist, bounds=ref["bounds"]), x


def signals(x, ref):
    """Warm only. X is known at the end of sampling. No realised demand in scores."""
    s, caps, f = ref["system"], ref["caps"], x["frames"]
    count = x["x"].sum(axis=2)
    require((count > 0).all(), "uncovered row")
    share = x["x"]*s.work[None]/count[:, :, None]
    forecast = x["rates"].sum(1)
    pred = np.einsum("ti,tij->tj", forecast[:, BUS], share)/caps[::8, :s.n]
    np.testing.assert_allclose(pred[1:], x["load"][1:, :s.n], rtol=1.e-10, atol=1.e-10)
    arrivals = x["history"].sum(1)
    lag = np.einsum("ti,tij->tj", arrivals[7:-1:8][:, BUS], share[1:])/caps[8::8, :s.n]/900.
    residual = x["offered"][1:, 0, :s.n]/caps[8::8, :s.n]
    steps = len(share)
    exposure = x["exposure"][1:, :s.n].sum(1)
    metrics = dict(predicted=pred[1:].max(1), previous_frame=lag.max(1),
                   prior_backlog=f[7:-1:8, 4], residual_cpu_s=residual.max(1),
                   cpu_occupancy=exposure/7200, peak=f[:, 4].reshape(steps, 8)[1:].max(1))
    return [dict(index=ref["index"], step=t, **{k: v[t-1] for k, v in metrics.items()})
            for t in range(1, steps)]


def describe_step(x, ref, t):
    s, f = ref["system"], x["frames"][8*t:8*t+8]
    n = s.n
    e, deploy = x["exposure"][t], x["x"][t]
    k = int(e[:n].argmax())
    hosting = np.flatnonzero(deploy[:, k])
    share = s.work[:, k]*deploy[:, k]/deploy.sum(1)
    arrived = x["history"][8*t:8*t+8].sum(1)
    caps = ref["caps"][8*t:8*t+8, k]
    intensity = arrived[:, BUS]@share/(900*caps)
    prior = x["history"][8*t-1].sum(0) if t else None
    forecast = x["rates"][t].sum(0)
    return dict(step=t, residence_s=e.sum(), cpu_s=e[:n].sum(), wire_s=e[n:-33].sum(),
        radio_s=e[-33:-1].sum(), startup_s=e[-1], frame_maxima_s=f[:, 17],
        backlog=f[:, 4], dominant_cpu=k, dominant_cpu_s=e[k],
        predicted_cpu=x["load"][t, k], observed_cpu=x["measured"][t, k],
        prior_residual=x["offered"][t, 0, k],
        prior_frame_cpu=None if t == 0 else prior[BUS]@share/(900*caps[0]),
        equal_assignment_by_arrival_frame=intensity,
        stages=[dict(stage=j, service=BUS[j], replicas=deploy[j].sum(), work=s.work[j, k],
                     predicted_cpu=forecast[BUS[j]]*share[j]/caps[0],
                     forecast_requests=7200*forecast[BUS[j]], arrivals=arrived[:, BUS[j]],
                     prior_frame=None if t == 0 else prior[BUS[j]]) for j in hosting])


def reconcile_frame(f, j):
    """Cost recognised on completion equals area plus released unfinished age."""
    def age(i):
        return f[i, 21]-f[i, 20] if i >= 0 else 0.
    before, after = age(j-1), age(j)
    gap = f[j, 2]-f[j, 3]
    np.testing.assert_allclose(before-after, gap, rtol=1.e-8, atol=1.e-5)
    require(min(before, after) >= -1.e-5, "negative carried age")
    return dict(frame=j, step=j//8, previous_active=f[j-1, 23] if j else 0,
                peak_active=f[j, 5], now_active=f[j, 23], completed=f[j, 1],
                before_age_s=before, after_age_s=after, completed_sum_s=f[j, 2],
                residence_s=f[j, 3], completion_minus_residence_s=gap,
                completed_cpu_wire_radio_s=f[j, 8:11], cpu_contested_s=f[j, 11],
                cpu_cross_s=f[j, 14], maximum_s=f[j, 17])


def tail(x, ref):
    f = x["frames"]
    j = int(f[:, 17].argmax())
    # A completion can refer to a request from a previous deployment or frame.
    birth_lo = max(0., j*900.-f[j, 17])
    birth_hi = f[j, 19]-f[j, 17]
    start = int(birth_lo//7200)
    peak = int(f[:, 4].argmax())//8
    steps = sorted(set(range(start, j//8+1)) | {peak})
    return dict(index=ref["index"], maximum_completion=reconcile_frame(f, j),
                possible_arrival_s=[birth_lo, birth_hi], peak_step=peak,
                blocks=[describe_step(x, ref, t) for t in steps])


def screen(rows):
    """Descriptive rankings only. Select by score within each whole panel, not by outcomes."""
    cpu = np.asarray([r["cpu_occupancy"] for r in rows])
    overflow = np.asarray([r["peak"] > 20 for r in rows])
    top = np.argsort(-cpu, kind="stable")[:10]
    details = [dict(**rows[i], rank={}) for i in top]
    scores = {}
    for name in ("predicted", "previous_frame", "prior_backlog", "residual_cpu_s"):
        values = np.asarray([r[name] for r in rows])
        cutoff = np.quantile(values, .9)
        take = values >= cutoff
        scores[name] = dict(p90=cutoff, selected=take.sum(), peak_gt_20_hits=overflow[take].sum(),
                            worst_ten_hits=take[top].sum(), cpu_share=cpu[take].sum()/cpu.sum())
        for d, j in zip(details, top, strict=True):
            d["rank"][name] = int((values > values[j]).sum()+1)
    return dict(steps=len(rows), peak_gt_20=overflow.sum(), scores=scores, worst_cpu=details)


def pooled(rows):
    n = sum(r["requests"] for r in rows)
    h = sum(r["hist"] for r in rows)
    require(n == h.sum(), "missing requests")
    parts = sum(r["components"] for r in rows)/n
    total = sum(r["total"] for r in rows)/n
    np.testing.assert_allclose(parts.sum(), total, rtol=1.e-8)
    tails = {}
    edges = np.exp2(np.arange(len(h)+1)/512.-24)
    for k in (4, 6, 7, 8, 9, 10):
        start = (24+k)*512
        mass = h[start:]
        tails[2**k] = dict(requests=int(mass.sum()), contribution_s=[
            float((mass*bound).sum()/n) for bound in (edges[start:-1], edges[start+1:])])
    return dict(systems=len(rows), requests=n, mean_s=total, components_s=parts.sum(0),
                cold_remaining_s=parts, peak=max(r["peak"] for r in rows),
                severe=sum(r["peak"] > 10000 for r in rows), long=sum(r["tail_s"] > 900 for r in rows),
                maximum_s=max(r["maximum"] for r in rows),
                **{k: percentile(h, p) for k, p in TAIL.items()}, at_least_s=tails)


def change(a, b):
    require([(r["index"], r["hash"], r["requests"]) for r in a] ==
            [(r["index"], r["hash"], r["requests"]) for r in b], "unpaired systems")
    x, y = (np.asarray([r["total"] for r in rows]) for rows in (a, b))
    n = np.asarray([r["requests"] for r in a])
    g = x-y
    delta = sum(r["components"]-s["components"] for r, s in zip(a, b, strict=True))/n.sum()
    np.testing.assert_allclose(delta.sum(), g.sum()/n.sum(), rtol=1.e-7, atol=1.e-8)
    ix = np.random.default_rng(19290571).integers(len(x), size=(4000, len(x)))
    ci = np.quantile(1-y[ix].sum(1)/x[ix].sum(1), [.025, .975])
    omit = 1-(y.sum()-y)/(x.sum()-x)
    return dict(saving_s=g.sum()/n.sum(), relative_gain=1-y.sum()/x.sum(), ci=ci,
                omit_one=[omit.min(), omit.max()], improved=(g > 0).sum(),
                gross_pos_s=g[g > 0].sum()/n.sum(), gross_neg_s=g[g < 0].sum()/n.sum(),
                cold_remaining_s=delta, components_s=delta.sum(0),
                systems=[dict(index=r["index"], from_s=x[i]/n[i], to_s=y[i]/n[i],
                    from_peak=r["peak"], to_peak=b[i]["peak"], contribution_s=g[i]/n.sum(),
                    gain_without=omit[i]) for i, r in enumerate(a)])


def group(data):
    points = {u: pooled(data[u]) for u in UPDATES}
    comparisons = {f"{a}_{b}": change(data[a], data[b]) for a, b in
                   ((512, 1000), (1000, 1536), (512, 1536))}
    latest = points[1536]["mean_s"]
    best = min(v["mean_s"] for v in points.values())
    floors = sum(r["bounds"] for r in data[1536])/points[1536]["requests"]
    require(floors[-1] <= best*(1+1.e-9), "observed below bound")
    gap = dict(floors_s=dict(zip(("radio_mandatory", *FLOORS), floors, strict=True)),
               best_whole_panel_s=best, possible_d_improvement_s=[latest-best, latest-floors[-1]],
               possible_joint_improvement_s=[latest-best, latest-floors[-2]])
    return dict(checkpoints=points, comparisons=comparisons, gap=gap)


def audit():
    train = sources()
    all_rows, tails, warm, revisions = {}, {}, {}, {}
    for first, (count, _) in PANELS.items():
        rows, revisions[first] = {}, {}
        for u in UPDATES:
            rows[u], revisions[first][u] = panel(first, u, train)
        data = {u: [] for u in UPDATES}
        tails[first], warm[first] = [], []
        for i in range(first, first+count):
            ref = frontier(first, i)
            for u in UPDATES:
                item, x = ledger(*rows[u][i], ref)
                data[u].append(item)
                if u == 1536:
                    tails[first].append(tail(x, ref))
                    warm[first].extend(signals(x, ref))
        all_rows[first] = data
    all_rows["day"] = {u: all_rows[0][u]+all_rows[24][u] for u in UPDATES}
    return dict(frontier_sha256=FRONT_SHA, training_sha256=TRAIN_SHA, checkpoints=CHECKPOINTS,
                panel_sha256=PANELS_SHA, revisions=revisions,
                groups={k: group(data) for k, data in all_rows.items()}, tails=tails,
                warm=dict(day=screen(warm[0]+warm[24]), long=screen(warm[36])),
                components=["cpu", "wire", "radio", "startup"], script_sha256=sha(Path(__file__)))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out")
    args = cli.parse_args(argv)
    dest = folder(args.out) if args.out else None
    require(dest is None or not dest.exists(), "choose a new output")
    result = audit()
    text = json.dumps(result, allow_nan=False, indent=2,
                      default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item())
    if dest is None:
        print(text)
    else:
        dest.mkdir()
        (dest/"report.json").write_text(text, encoding="utf8")
        print(dest)


if __name__ == "__main__":
    main()
