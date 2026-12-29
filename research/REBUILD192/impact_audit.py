"""Read-only, no simulator or model execution. Audit the IMPACT development study.

python -B -m research.REBUILD192.impact_audit --run impact_h3 --out impact_review_h3
python -B -m research.REBUILD192.impact_audit --run impact_h5 --out impact_review_h5

Check every registered source update and successor, reconstruct the flags and
holding-cost coefficients, and audit geometry from logs and archived parameters.
The conditional KL and raw score-vector summaries are measured inputs, not
independently regenerated logits or gradients. Do not treat adjacent updates as
independent. Only write to a new output directory once verification passes.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/results/REBUILD192"
PLAN = {"impact_h3": ("h3_duration", 1409, 1535),
        "impact_h5": ("h5_exposure", 385, 511)}
MODES = ("actual", "before", "other", "both")
TAPES = set("history x frames hist pulls resources pairs exposure paths logp count rates load measured offered".split())
SERIOUS = 10000
EPS = 1e-12
SEED = 192941


def check(cond, *msg):
    if not cond:
        raise ValueError(msg)


def close(x, y, msg, rtol=1e-9, atol=1e-11):
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False, err_msg=str(msg))


def ratio(x, y):
    return x/y if y else None


def encode(obj):
    return json.dumps(obj, default=lambda a: a.tolist(), ensure_ascii=False, allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Evidence:
    def __init__(self):
        self.checksums = {}

    def data(self, path, lines=None):
        if lines is None:
            b = path.read_bytes()
        else:
            with path.open("rb") as f:
                rows = [f.readline() for _ in range(lines)]
            check(all(row.endswith(b"\n") for row in rows), path, lines)
            b = b"".join(rows)
        self.checksums[path.relative_to(ROOT).as_posix()] = dict(bytes=len(b), lines=lines, sha256=digest(b))
        return b

    def read(self, path):
        return json.loads(self.data(path))

    def array(self, path):
        with np.load(io.BytesIO(self.data(path)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def checkpoint(self, path, u):
        b = self.data(path / f"w{u:05d}.pt")
        ck = torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
        check((ck["seed"], ck["update"]) == (SEED, u), "checkpoint", u)
        x = np.concatenate([v.numpy().ravel() for v in ck["actor"].values()])
        t = np.asarray(ck["response"]["table"])
        check(np.isfinite(x).all() and np.isfinite(t).all(), u, "finite checkpoint")
        return digest(b), x, t


def match(key, a, b):
    check(a.dtype == b.dtype and np.array_equal(a, b), "mismatch", key)


def verify(r, tape, update):
    tag = (update, r["index"], r["arm"])
    check((r["update"], r["steps"], r["seed"], r["split"]) == (update, 12, SEED, "fit"), tag)
    check(set(tape) == TAPES and all(np.isfinite(x).all() for x in tape.values()), tag, "fields")
    f, x = tape["frames"], tape["x"]
    n = r["requests"]
    check(f.shape == (96, 24) and n > 0 and n == f[:, 0].sum() == f[:, 1].sum() == tape["hist"].sum(), tag, "n")
    check(np.array_equal(f[:, 23], np.cumsum(f[:, 0]-f[:, 1])) and f[-1, 23] == 0
          and np.array_equal(f[:-1, 4], f[:-1, 23]) and r["backlog"] == f[:, 4].max()
          and r["drain"] == f[-1, 4], tag, "drain")
    step = tape["exposure"].sum(1)
    close(step, f[:, 3].reshape(12, 8).sum(1), tag, 2e-8, 1e-7)
    close(step.sum(), r["total"], tag, 1e-8)
    close([f[-1, 20], f[:, 2].sum(), r["delay"]*n], r["total"], tag, 1e-8)
    close([r["raw_return"], r["reward"]], [-r["delay"], -r["delay"]/(1+r["delay"])], tag)
    check(x.shape == (12, 22, r["nodes"]) and ((x == 0) | (x == 1)).all() and (x.sum(2) >= 1).all(),
          tag, "matrix")
    count, paths = tape["count"], tape["paths"]
    check(np.array_equal(count, x.sum((1, 2))+1) and count.sum() == len(tape["logp"]) == len(paths),
          tag, "trace lengths")
    for a, ids in zip(x, np.split(paths, count.cumsum()[:-1]), strict=True):
        check(ids[-1] == a.size and np.array_equal(np.sort(ids[:-1]), np.flatnonzero(a)), tag, "trace")
    close(x.sum()/12, r["copies"], tag)
    return step, f[:, 4].reshape(12, 8).max(1) > SERIOUS


def external(a, b, x, y):
    check(all(a[k] == b[k] for k in ("index", "hash", "nodes", "requests")), "exogenous", a["index"])
    for k in ("history", "rates"):
        match(k, x[k], y[k])
    match("arrivals", x["frames"][:, 0], y["frames"][:, 0])
    match("capacity", x["offered"][:, 2], y["offered"][:, 2])


def batch(evidence, path, rows, u, log):
    check(len(rows) == 4 and log["update"] == u, "incomplete", u)
    tapes, areas, flags = [], [], []
    for j, r in enumerate(rows):
        h = hashlib.sha256(f"192-v1/fit/{SEED}/{('estate', u, j//2)}".encode()).digest()
        index = int.from_bytes(h[:8], "little")
        check((r["index"], r["arm"]) == (index, j % 2), u, "order")
        tape = evidence.array(path / f"e{u:05d}_{index}_{j%2}.npz")
        area, severe = verify(r, tape, u)
        if j % 2:
            external(rows[j-1], r, tapes[-1], tape)
        tapes.append(tape)
        areas.append(area)
        flags.append(severe)
    total = sum(r["total"] for r in rows)
    n = sum(r["requests"] for r in rows)
    close([log["delay"], log["mean_reward"], log["peak"]],
          [total/n, np.mean([r["reward"] for r in rows]), max(r["backlog"] for r in rows)], u)
    return rows, tapes, np.array(areas), np.array(flags)


def geometry(rec, norm, logged, tag):
    a, b, d, c = (rec[k] for k in ("reference", "norm", "distance", "cosine"))
    close([a, b], [norm, .04*logged], tag)
    check(d >= 0 and abs(c) <= 1+1e-10, tag)
    close(d*d, a*a+b*b-2*a*b*c, tag, atol=1e-13)
    return d*d, (a*a-b*b+d*d)/2


def future(x):
    return x[::-1].cumsum()[::-1]


def source(old, new, log, current, rec):
    u = log["update"]
    rows, _, area, flag = current
    episode = flag.any(1)
    masks = flag.reshape(2, 2, 12).any(1)
    affected = masks.any(1)
    check(bool(affected.any()) == (rec is not None), "selection", u)
    delay = np.array([r["delay"] for r in rows])
    reward = -np.array([r["reward"] for r in rows])
    delta = np.linalg.norm(old[1]-new[1])
    table = np.linalg.norm(old[2]-new[2])
    close([log["delta"], .04*log["direction_norm"]], delta, u)
    parts = []
    if rec is not None:
        check((rec["update"], rec["before_sha"], rec["after_sha"]) == (u, old[0], new[0]), "weights", u)
        close(rec["all_table_step"], table, u)
        score = rec["score"]
        check((score["severe_pairs"], score["severe_steps"]) == (affected.sum(), masks.sum()), "mask", u)
        for k in ("raw_norm", "direction_norm", "cosine"):
            close(log[k], score[k], (u, k))
        d2, projection = geometry(rec["without_gradient"], delta, score["other_direction_norm"], u)
        only2, _ = geometry(rec["only_severe"], delta, score["severe_direction_norm"], u)
        dropped = rec["severe_table_change"]
    else:
        d2 = projection = only2 = dropped = 0.
    for i, (p, mask) in enumerate(zip(log["pair"], masks, strict=True)):
        gap = area[2*i]-area[2*i+1]
        full = future(gap)
        check(p["max_error"] <= 1e-7 and np.array_equal(mask, p["severe"]), u, i, "replay")
        close(p["source_area_gap"], -np.diff(np.r_[full, 0.]), u, atol=1e-5)
        terms = np.asarray(p["contribution_norm"])
        close(p["severe_part"], terms[mask].sum()/(terms.sum()+1e-20), u)
        a, b, c = p["norm"], p["norm"], 0.
        if rec is not None:
            q = score["pair"][i]
            for k in p:
                close(q[k], p[k], (u, i, k), 1e-8, 1e-7)
            b, c = q["other_norm"], q["flagged_norm"]
            close(q["step_area_gap"], gap, u)
            close(q["return_to_go"], full, u)
            close(q["other_return_to_go"], future(np.where(mask, 0., gap)), u)
            close(q["severe_return_to_go"], future(np.where(mask, gap, 0.)) if mask.any() else full, u)
            close(q["severe_norm"], c if mask.any() else a, u)
            check(b >= 0 and c >= 0 and abs(b-c) <= a*(1+1e-8)+1e-5 and a <= (b+c)*(1+1e-8)+1e-5, u)
            if not mask.any():
                close([b, c], [a, 0.], u)
            elif affected.sum() == 1:
                # In a one-pair deletion the other system cancels exactly.
                for control, residual, dist2 in ((b, c, d2), (c, b, only2)):
                    sq = (a/(a+EPS))**2+(control/(control+EPS))**2
                    prod = (a*a+control*control-residual*residual)/((a+EPS)*(control+EPS))
                    if control == 0:
                        prod = 0.
                    close(dist2, .02**2*(sq-prod), (u, i, "drop direction"), 2e-6, 1e-10)
        parts.append(dict(raw=a, other=b, flagged=c, flagged_dot=(a*a+c*c-b*b)/2,
                          term_mass=terms.sum(), flagged_term_mass=terms[mask].sum(),
                          area_gap_mass=np.abs(gap).sum(), flagged_gap_mass=np.abs(gap[mask]).sum()))
    a, b = [p["raw"] for p in parts]
    ra, rb = a/(a+EPS), b/(b+EPS)
    check(ra*rb > 0, u, "zero pair, inspect separately")
    cos = (4*log["direction_norm"]**2-ra*ra-rb*rb)/(2*ra*rb)
    check(abs(cos) <= 1+1e-8, u, "pair cosine")
    close(log["raw_norm"]**2, a*a+b*b+2*a*b*cos, u)
    for i, v in enumerate((ra, rb)):
        parts[i]["delta_projection"] = .02**2*(v*v+ra*rb*cos)
    close(sum(p["delta_projection"] for p in parts), delta*delta, u)
    return dict(affected=bool(affected.any()), requests=sum(r["requests"] for r in rows),
                total=area.sum(), episode_total=area[episode].sum(), step_total=area[flag].sum(),
                pair_step_total=(area[::2]+area[1::2])[masks].sum(),
                raw_return_abs=delay.sum(), affected_return_abs=delay[episode].sum(),
                reward_abs=reward.sum(), affected_reward_abs=reward[episode].sum(),
                over_episodes=episode.sum(), over_steps=flag.sum(), over_pair_steps=masks.sum(),
                over_pairs=affected.sum(), pair_flags=affected, pairs=parts,
                raw_norm=log["raw_norm"], delta=delta, removed_sq=d2, removed_dot=projection,
                only_severe_distance_sq=only2, table_delta=table, table_removed=dropped)


def successors(evidence, path, successor, rec, u):
    rows, tapes, _, _ = successor
    trials = []
    if rec:
        check(len(rec["trials"]) == 4, u)
    for j, (r, ref) in enumerate(zip(rows, tapes, strict=True)):
        trial = dict(index=r["index"], arm=r["arm"], hash=r["hash"], requests=r["requests"])
        variants = dict(actual=(r, ref))
        if rec:
            records = rec["trials"][j]
            z = evidence.array(path / f"{u}_{r['index']}_{r['arm']}.npz")
            expected = {m+"_"+k for m in MODES for k in TAPES}
            expected.update(m+"_"+k for m in MODES[1:] for k in ("kl", "score_gap"))
            check(set(z) == expected and set(records) == set(MODES), u, "variants")
            for k in TAPES:
                match(k, ref[k], z["actual_"+k])
            for k, v in r.items():
                if k not in ("wall_s", "actor_s", "engine_s"):
                    check(v == records["actual"][k], u, k, "actual row")
            for m in MODES[1:]:
                row = records[m]
                check(row["arm"] == j % 2, u, "arm")
                t = {k: z[m+"_"+k] for k in TAPES}
                verify(row, t, None)
                external(r, row, ref, t)
                kl, score_gap = z[m+"_kl"], z[m+"_score_gap"]
                check(kl.shape == score_gap.shape == (12,) and np.isfinite(score_gap).all()
                      and np.isfinite(kl).all() and kl.min() >= -1e-8, u, "KL")
                close(kl, row["kl"], u)
                variants[m] = row, t
        else:
            variants.update(other=(r, ref), both=(r, ref))
        for m, (row, tape) in variants.items():
            bits = (tape["x"] != ref["x"]).sum((1, 2))
            if rec:
                check(np.array_equal(bits, records[m]["differ"]), u, m, "differ")
            trial[m] = dict(total=row["total"], backlog=row["backlog"], bits=bits,
                            kl=row["kl"] if rec and m != "actual" else np.zeros(12))
        trial["table_bits"] = (variants["other"][1]["x"] != variants["both"][1]["x"]).sum((1, 2))
        trials.append(trial)
    return trials


def pressure(rows):
    src = [r["source"] for r in rows]
    pairs = [p for s in src for p in s["pairs"]]
    def col(k):
        return sum(s[k] for s in src)
    def field(k):
        return sum(p[k] for p in pairs)
    affected = [s for s in src if s["affected"]]
    sq = sum(s["delta"]**2 for s in src)
    raw2 = sum(p["raw"]**2 for p in pairs)
    severe_pairs = [p for s in src for p, on in zip(s["pairs"], s["pair_flags"]) if on]
    return dict(updates=len(rows), affected=len(affected), pairs=len(pairs), severe_pairs=col("over_pairs"),
                episodes=4*len(src), severe_episodes=col("over_episodes"),
                pair_steps=24*len(src), severe_pair_steps=col("over_pair_steps"),
                arm_steps=48*len(src), severe_arm_steps=col("over_steps"),
                requests=col("requests"), delay_s=col("total")/col("requests"),
                severe_episode_area_share=col("episode_total")/col("total"),
                severe_arm_step_area_share=col("step_total")/col("total"),
                severe_pair_step_area_share=col("pair_step_total")/col("total"),
                severe_episode_abs_raw_return_share=col("affected_return_abs")/col("raw_return_abs"),
                severe_episode_abs_display_reward_share=col("affected_reward_abs")/col("reward_abs"),
                severe_gap_l1_share=ratio(field("flagged_gap_mass"), field("area_gap_mass")),
                severe_term_norm_share=ratio(field("flagged_term_mass"), field("term_mass")),
                severe_pair_raw_sq_share=sum(p["raw"]**2 for p in severe_pairs)/raw2,
                severe_step_raw_sq_ratio=sum(p["flagged"]**2 for p in pairs)/raw2,
                severe_step_raw_projection=field("flagged_dot")/raw2,
                severe_pair_delta_projection=sum(p["delta_projection"] for p in severe_pairs)/sq,
                affected_update_delta_sq_share=sum(s["delta"]**2 for s in affected)/sq,
                removed_delta_sq_ratio=col("removed_sq")/sq,
                removed_delta_projection=col("removed_dot")/sq,
                severe_only_delta_sq_error=col("only_severe_distance_sq")/sq,
                removed_table_sq_ratio=ratio(sum(s["table_removed"]**2 for s in src),
                                             sum(s["table_delta"]**2 for s in src)))


def signs(v):
    a = np.asarray(v)
    return dict(wins=int((a < 0).sum()), ties=int((a == 0).sum()), losses=int((a > 0).sum()))


def contrast(rows, name, left="actual"):
    # Negative differences favour left. Never difference KL for other vs both.
    ts = [t for r in rows for t in r["trials"]]
    x = np.array([t[left]["total"] for t in ts])
    y = np.array([t[name]["total"] for t in ts])
    n = np.array([t["requests"] for t in ts])
    px = np.array([t[left]["backlog"] for t in ts])
    py = np.array([t[name]["backlog"] for t in ts])
    bits = np.array([t[name]["bits"] if left == "actual" else t["table_bits"] for t in ts])
    gap = (x-y).reshape(-1, 4).sum(1)
    g = int(np.abs(gap).argmax())
    denom = n.sum()
    def subset(mask):
        return dict(episodes=int(mask.sum()), requests=n[mask].sum(),
                    left_s=ratio(x[mask].sum(), n[mask].sum()), right_s=ratio(y[mask].sum(), n[mask].sum()),
                    gap_s=ratio((x-y)[mask].sum(), n[mask].sum()), gap_per_all_s=(x-y)[mask].sum()/denom,
                    **signs((x-y)[mask]))
    def action(a):
        d = dict(count=a.size, changed=int((a>0).sum()), bits=a.mean())
        return d
    report = dict(updates=len(rows), requests=denom, episodes=len(ts), left_s=x.sum()/denom,
                  right_s=y.sum()/denom, right_median_s=np.median(y/n), gap_s=gap.sum()/denom,
                  right_over=int((py>SERIOUS).sum()), left_over=int((px>SERIOUS).sum()),
                  by_update=signs(gap), by_system=signs((x-y).reshape(-1, 2).sum(1)), by_episode=signs(x-y),
                  most_influential=rows[g]["update"], max_absolute_gap_per_all_s=gap[g]/denom,
                  without_it_s=ratio(np.delete(gap, g).sum(), denom-n.reshape(-1, 4)[g].sum()),
                  gains_per_all_s=gap[gap<0].sum()/denom, losses_per_all_s=gap[gap>0].sum()/denom,
                  all_matrices=action(bits), first=action(bits[:, 0]), later=action(bits[:, 1:]),
                  both_over=subset((px>SERIOUS) & (py>SERIOUS)),
                  left_only_over=subset((px>SERIOUS) & (py<=SERIOUS)),
                  right_only_over=subset((px<=SERIOUS) & (py>SERIOUS)),
                  neither_over=subset(np.maximum(px, py)<=SERIOUS),
                  both_strict_posthoc=subset(np.maximum(px, py)<=20))
    if left == "actual":
        kl = np.array([t[name]["kl"] for t in ts])
        for k, v in (("all_matrices", kl), ("first", kl[:, 0]), ("later", kl[:, 1:])):
            report[k]["mean_conditional_kl"] = v.mean()
    return report


def panel(rows, before):
    result = {m: contrast(rows, m) for m in MODES if m != "before" or before}
    result["other_minus_both"] = contrast(rows, "both", "other")
    return result


def crosscheck(report, official, n):
    check((official["physical_batches"], official["successor_episodes"]) == (n, 4*n), "official count")
    for m in MODES:
        r, saved = report[m], official["groups"][m]
        for k, v in dict(requests=r["requests"], delay=r["right_s"], median=r["right_median_s"],
                         over=r["right_over"], kl=r["all_matrices"]["mean_conditional_kl"],
                         first_kl=r["first"]["mean_conditional_kl"], first_changed=r["first"]["changed"],
                         changed=r["all_matrices"]["changed"], bits=r["all_matrices"]["bits"],
                         actual_minus_s=r["gap_s"], wins_for_actual=r["by_update"]["wins"],
                         ties=r["by_update"]["ties"], most_influential=r["most_influential"],
                         without_it_s=r["without_it_s"]).items():
            close(v, saved[k], (m, k), 1e-10, 1e-9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", choices=PLAN, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    check(args.out.isascii() and args.out.replace("_", "").isalnum(), "output name")
    out = BASE / args.out
    check(not out.exists(), "output already exists", out)
    torch.set_num_threads(1)
    path = BASE / args.run
    source_name, first, last = PLAN[args.run]
    src = BASE / source_name
    ev = Evidence()
    for script in (Path(__file__).resolve(), ROOT/"research/REBUILD192/IMPACT.md", ROOT/"training/impact192.py"):
        ev.data(script)
    runs = [ev.read(folder/"run.json") for folder in (src, path)]
    design = ev.read(path/"design.json")
    check((design["first"], design["last"]) == (first, last), "design")
    check(digest(ev.data(ROOT/"research/REBUILD192/cost_direction.py")) == design["decomposition"], "decompose")
    log_bytes = ev.data(src/"updates.jsonl", last+1)
    check(digest(log_bytes) == design["sha"], "update hash")
    logs = list(map(json.loads, log_bytes.splitlines()))
    episodes = list(map(json.loads, ev.data(src/"episodes.jsonl", (last+1)*4).splitlines()))
    check(all(r["update"] == i for i, r in enumerate(logs, 1)), "log order")
    official = ev.read(path/"summary.json")
    selected = [i for i in range(first, last+1) if any(any(p["severe"]) for p in logs[i-1]["pair"])]
    check(selected == design["included"] == sorted(int(f.stem) for f in path.glob("*.json") if f.stem.isdigit()),
          "incomplete impact records")
    check(len(list(path.glob("*.npz"))) == 4*len(selected), "unexpected impact tape count")
    def fetch(u):
        return batch(ev, src, episodes[4*(u-1):4*u], u, logs[u-1])
    rows = []
    current = fetch(first)
    old = ev.checkpoint(src, first-1)
    for u in range(first, last+1):
        new = ev.checkpoint(src, u)
        record = ev.read(path/f"{u}.json") if u in selected else None
        attribution = source(old, new, logs[u-1], current, record)
        successor = fetch(u+1)
        trials = successors(ev, path, successor, record, u)
        rows.append(dict(update=u, source=attribution, trials=trials))
        current, old = successor, new
    affected = [r for r in rows if r["source"]["affected"]]
    check(len(rows) == 127 and [r["update"] for r in affected] == selected, "coverage")
    limited = panel(affected, True)
    crosscheck(limited, official, len(affected))
    report = dict(run=args.run, source=source_name, first=first, last=last,
                  revisions=[r["revision"] for r in runs], all_source=pressure(rows),
                  affected_source=pressure(affected), all_successors=panel(rows, False),
                  affected_successors=limited, identity_updates=len(rows)-len(affected),
                  checks=dict(source_tapes=4*(last-first+2), effect_tapes=4*len(selected),
                              checkpoints=last-first+2, registered_summary_reproduced=True),
                  interpretation=[
                      "All effects use actual minus named alternative, except other_minus_both. Negative favours the first.",
                      "Unflagged updates use exact other=both=actual identities. Before only exists for affected updates.",
                      "Source arm and pair step shares count accrued residence area, including drain. Display reward does not train the Actor.",
                      "Raw gradient projections stack distinct pairs. Flagged dot raw = (raw²+flagged²-other²)/2. Squared norms do not add.",
                      "Delta projections stack actual updates. Drop projection = sum((actual-other) dot actual)/sum(actual²), after renormalization.",
                      "Unchanged pairs also contribute to the severe-only control. Table contrasts hold the other Actor fixed.",
                      "Only first matrices have a common cold state. Later physical states may diverge. KL is measured along actual prefixes.",
                      "Score vectors, full conditional logits, alternate weights and random keys are not in the ledgers. Geometry and KL checks use recorded diagnostics.",
                      "Strict strata are post-hoc episodes with both frame-end peaks <=20. Over means >10000 in either pre-drain frame-end ledger.",
                      "Adjacent updates and arms are dependent. These are single-seed one-day developer samples, not long-run, blind, or from-scratch causal validation.",
                  ])
    body = "".join(encode(r)+"\n" for r in rows)
    summary = encode(report)+"\n"
    manifest = encode(dict(inputs=ev.checksums, outputs={k: digest(v.encode()) for k, v in
                           (("updates.jsonl", body), ("summary.json", summary))}))+"\n"
    out.mkdir()
    for name, data in (("updates.jsonl", body), ("summary.json", summary), ("manifest.json", manifest)):
        (out/name).write_bytes(data.encode())
    print(encode(report["all_source"]))
    for k, group in (("affected", limited), ("all", report["all_successors"])):
        for name, r in group.items():
            print(k, name, r["requests"], r["right_s"], r["gap_s"], r["by_update"], r["without_it_s"])


if __name__ == "__main__":
    main()
