"""Boundary and evaluation checks isolated from policy inference."""
import json

import numpy as np
import torch

from agents.deployment.distribution import Action, sample
from training.environment import CURRENT_ENGINE, Environment, OBSERVER, load_library, read_catalog, read_routes
from training.rollout import advance, observe, progress_between, rollout, screen, stamp, traffic_rates, unpack

REFERENCE = CURRENT_ENGINE.with_name("acceptance148.json")


def observer(cfg, devices, digest):
    if digest(OBSERVER) != cfg["observer_sha256"]:
        raise RuntimeError("incorrect training observer")
    dll = load_library(OBSERVER)
    if not all(hasattr(dll, k) for k in ("rebuild95_read", "rebuild138_read", "rebuild130_tail")):
        raise RuntimeError("missing audit exports")
    _, catalog, routes = devices
    np.testing.assert_array_equal(read_routes(dll), routes)
    other = read_catalog(dll)
    for name in ("stages", "nodes", "links"):
        np.testing.assert_array_equal(getattr(other, name), getattr(catalog, name))
    return dll


def verify_observer(dll, rows, reserve):
    """On server only. Same initial actions and horizons on both builds."""
    count = 0
    for row in rows[:2]:
        with Environment(dll, row["seed"], 168, occupancy=True) as env:
            totals = env.traffic_totals()
            previous = (0, 0.)
            for t, ref in enumerate(row["steps"][:2]):
                if stamp(*env.observe(), env.resources()) != ref["stamp"]:
                    raise ArithmeticError("observer inputs differ")
                reserve(1)
                x = unpack(ref["packed"])
                obs = advance(env, Action(x, ref["lp"]), t, previous)
                if any(obs[k] != ref[k] for k in ("report", "risk", "fingerprint", "links", "cpu", "packed")):
                    raise ArithmeticError("observer changed trajectory")
                after = env.traffic_totals()
                dispatch, hops, shared = traffic_rates(totals, after)
                if (not dispatch.any() or not hops.any() or not shared.any()
                        or dispatch[x == 0].any()):
                    raise ArithmeticError("observer counters invalid")
                totals = after
                previous = obs["report"]["arrived"], obs["risk"]["area"]
                count += 1
                if obs["risk"]["reason"]:
                    break
    return count


def compare_reference(seed, rows):
    reference = json.loads(REFERENCE.read_bytes())["stopped"][str(seed)]
    results = []
    if list(map(int, reference)) != [r["seed"] for r in rows]:
        raise ValueError("wrong holdout seeds")
    for r in rows:
        old = reference[str(r["seed"])]
        first = r["steps"][0]
        if (first["stamp"] != old["input"] or
                (first["report"]["time"] == 7200 and str(first["fingerprint"]) != old["first"])):
            raise ArithmeticError("REBUILD148 first-period pairing failed")
        results.append(dict(scene=r["seed"], previous_stop_h=old["seconds"]/3600,
                            status=r["status"], observed_h=r["seconds"]/3600,
                            later=r["seconds"] > old["seconds"], settled_s=r["delay"]))
    return dict(pairs=results, later=sum(v["later"] for v in results),
                settled=sum(r["status"] == "settled" for r in rows))


def compare_decoders(trial, initial, model, seed):
    cfg = trial.cfg
    arms = {}
    for net, name, k in ((initial, "sampled", 0), (model, "direct", cfg["updates"]),
                         (model, "sampled", cfg["updates"])):
        tag = f"{seed}-{name}-{k:04}"
        trial.meta["current"] = tag
        rows = rollout(trial.dll, trial.pool, net.eval(), cfg["probe_seeds"],
                       cfg["horizon"], 15104, trial.reserve, stochastic=name == "sampled")
        trial.log(tag, dict(kind=name, seed=seed, update=k, **screen(rows)), rows=rows)
        arms[name if k else "initial"] = rows
    before, after, direct = arms["initial"], arms["sampled"], arms["direct"]
    def success(row):
        return row["status"] == "window" and row["sum_s"] < 1
    # The first draw is already available inside the four-period window.
    # Use seven additional one-period draws, always count stops as misses.
    from training.rollout import summarize, pairing
    draws = [[summarize(r["seed"], 0, r["steps"][:1], 1) for r in arm] for arm in (before, after)]
    for j in range(1, 8):
        for net, dest in zip((initial, model), draws):
            rows = rollout(trial.dll, trial.pool, net.eval(), cfg["probe_seeds"],
                           1, 15104+j, trial.reserve, stochastic=True)
            for row in rows:
                row["rep"] = j
            dest.extend(rows)
    pairing([(r["seed"], r["steps"]) for group in draws for r in group])
    rates = [np.array([success(r) for r in group]).reshape(8, 8).sum(0) for group in draws]
    first = dict(draws_per_scene=8, scenes=cfg["probe_seeds"], before=rates[0].tolist(),
                 after=rates[1].tolist(), improved_scenes=int((rates[1] > rates[0]).sum()),
                 worse_scenes=int((rates[1] < rates[0]).sum()),
                 initial_rate=float(rates[0].sum()/64), final_rate=float(rates[1].sum()/64))
    trial.log(f"{seed}-first-draws", dict(seed=seed, kind="first_draws", **first),
              initial=draws[0], final=draws[1])
    return dict(first=first, initial=screen(before), sampled=screen(after), direct=screen(direct),
                changes=progress_between(before, after), decoding=progress_between(after, direct),
                gained=sum(success(y) and not success(x) for x, y in zip(before, after)),
                lost=sum(success(x) and not success(y) for x, y in zip(before, after)))


def review(path, seed, acceptance, comparison):
    """Keep the official verdict, and expose evidence it does not cover."""
    records = [json.loads(line) for line in (path/"metrics.jsonl").read_text().splitlines()]
    dev = [r for r in records if r["seed"] == seed and r["kind"] == "dev"]
    windows = []
    for start in range(1, 257, 16):
        rows = [r for r in records if r["seed"] == seed and r["kind"] == "train"
                and start <= r["update"] < start+16]
        n = sum(r["decisions"] for r in rows)
        windows.append(dict(end=start+15, decisions=n, risk=sum(r["risk"] for r in rows),
                            observed_s=sum(r["residence_s"] for r in rows)/sum(r["arrivals"] for r in rows),
                            reward=sum(r["reward"]*r["decisions"] for r in rows)/n))
    return dict(two_week=acceptance["verdict"], training=windows,
                dev=[{k:r[k] for k in ("update","risk","severe","observed_s","under_one")} for r in dev],
                more_sampled_under_one=comparison["gained"] > comparison["lost"],
                rapid_convergence="requires_curve_review")


@torch.no_grad()
def check_observer(cfg, devices, dll, agent):
    """Time zero only. No initial action may depend on training counters."""
    original, cat, routes = devices
    n = 0
    for scene in cfg["development_seeds"]:
        with Environment(dll, scene, 168, occupancy=True) as b, Environment(
                original, scene, 168, occupancy=True) as a:
            initial = b.traffic_totals()
            if initial[0] != 0 or any(v.any() for v in initial[1:]):
                raise ArithmeticError("nonempty initial counters")
            np.testing.assert_array_equal(a.resources(), b.resources())
            np.testing.assert_array_equal(a.observe()[0], b.observe()[0])
            for seed in cfg["seeds"]:
                x, d = sample(agent(cat, routes, seed).eval(), [observe(b)], None)
                y, ref = sample(agent(cat, routes, seed).eval(), [observe(a)], None)
                np.testing.assert_array_equal(x[0].action, y[0].action)
                torch.testing.assert_close(d.logp, ref.logp, rtol=0, atol=0)
                b.validate_layout(x[0].action)
                n += 1
            assert b.report().time == a.report().time == 0
    return dict(matched_initial_actions=n, simulation_seconds=0)


def audit(path, status):
    """Reconstruct the endpoint and training windows without a model or native calls."""
    from training.learning import feedback
    from training.rollout import assess, pairing, summarize
    if status["state"] != "done":
        raise ValueError("unfinished run has no final verdict")
    cfg = status["config"]
    def check(condition, name):
        if not condition:
            raise ValueError("audit mismatch: "+name)
    def read(name):
        return json.loads((path/(name+".json")).read_bytes())
    def restore(rows, ids, horizon):
        check([r["seed"] for r in rows] == ids, "scene IDs")
        return [summarize(r["seed"], r["rep"], r["steps"], horizon) for r in rows]

    check(status["calls"] <= status["planned_max"] <= 22800, "budget")
    result = {}
    for seed in cfg["seeds"]:
        key = str(seed)
        end = cfg["updates"]
        hold = [restore(read(f"{seed}-holdout-{k:04}")["rows"], cfg["test_seeds"], 168)
                for k in (0, end)]
        verdict = assess(*hold, cfg["test_seeds"])
        check(verdict == status["assessment"][key], "two-week verdict")
        draws = read(f"{seed}-first-draws")
        samples = [restore(draws[arm], cfg["probe_seeds"]*8, 1) for arm in ("initial", "final")]
        pairing([(r["seed"], r["steps"]) for group in samples for r in group])
        first = status["decoder_comparison"][key]["first"]
        for group, label in zip(samples, ("before", "after")):
            check([r["rep"] for r in group] == np.repeat(np.arange(8), 8).tolist(), "draw IDs")
            counts = [screen(group[i::8])["under_one"] for i in range(8)]
            check(counts == first[label], "per-scene sampling")
        checks = []
        for k in [0]+cfg["checkpoints"]:
            rec = read(f"{seed}-dev-{k:04}")
            dev = restore(rec["rows"], cfg["development_seeds"], cfg["horizon"])
            checks.extend((r["seed"], r["steps"]) for r in dev)
            check(all(rec["metrics"][name] == value for name,value in screen(dev).items()), "dev")
        pairing(checks)
        last = {}
        windows = []
        total = 0
        for k in range(1, end+1):
            if (k-1)%16 == 0:
                group = []
            rec = read(f"{seed}-train-{k:04}")
            blocks = rec["transitions"]
            check(len(blocks) == cfg["steps"]-int(k % cfg["short_every"] == 0), "step count")
            for block in blocks:
                check(len(block) == cfg["lanes"], "batch width")
                for i, row in enumerate(block):
                    old, t, area = last.get(i, (None, 0, 0.))
                    check((old is None or old == row["seed"]) and row["period"] == t+1, "trace")
                    area += row["delta"]
                    charge = feedback(row["delta"], area, t+1, row["risk"])
                    check(np.allclose(charge, row["costs"], rtol=1e-10, atol=1e-12)
                          and abs(sum(charge)+row["reward"]) < 1e-10, "reward")
                    check(row["terminal"] == (row["risk"] or row["settled"])
                          and row["risk"] == bool(row["reason"]), "terminal")
                    check(unpack(row["packed"]).sum(1).tolist() == row["copies"]
                          and min(row["copies"]) >= 1, "layout")
                    last[i] = (None, 0, 0.) if row["terminal"] else (row["seed"], t+1, area)
                    total += 1
                    group.append(row)
            check(rec["metrics"]["credited_total"] == total-(k < end)*cfg["lanes"], "credit count")
            if k%16 == 0:
                n = len(group)
                seconds = sum(r["delta"] for r in group)/sum(r["arrivals"] for r in group)
                rate = sum(not r["risk"] and r["delta"] < r["arrivals"] for r in group)/n
                layout_counts = np.array([r["copies"] for r in group])
                windows.append(dict(update=k, reward=sum(r["reward"] for r in group)/n,
                                    by_stage=layout_counts.mean(0).tolist(),
                                    single=float((layout_counts == 1).sum(1).mean()),
                                    over_sixty=float((layout_counts.sum(1)>60).mean()),
                                    observed_s=seconds, under_one_rate=rate,
                                    stop_rate=sum(r["risk"] for r in group)/n,
                                    copies=sum(sum(r["copies"]) for r in group)/n))
        for a,b in zip(windows, status["evidence"][key]["training"], strict=True):
            check(np.allclose([a["reward"],a["observed_s"]], [b["reward"],b["observed_s"]]), "curve")
        before_n, after_n = sum(first["before"]), sum(first["after"])
        check(before_n/64 == first["initial_rate"] and after_n/64 == first["final_rate"], "rates")
        flags = []
        if not verdict["capacity"]:
            flags.append("two_week_capacity_or_delay_failed")
        if verdict["verdict"] != "passed":
            flags.append("paired_"+verdict["verdict"])
        if after_n <= before_n:
            flags.append("no_improvement_in_sampled_success")
        if any(r["delay"] is not None and r["delay"] >= 1 for r in hold[1]):
            flags.append("individual_scene_at_or_above_one_second")
        result[key] = dict(verdict=verdict, credited=total, first=first,
                           concerns=flags, sample_gain_pp=100*(after_n-before_n)/64,
                           settled_delays_s=[r["delay"] for r in hold[1]], windows=windows)
    return dict(commit=status["version"]["commit"], verification="consistent",
                conclusion="unmet_or_incomplete" if any(r["concerns"] for r in result.values())
                else "review_curves_and_failure_rates", seeds=result)


def curves(result):
    """Standalone report. Plot the same raw 16-update windows exported in audit.json."""
    from html import escape
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Agent-D 验收</title>',
            '<style>body{margin:3% auto;max-width:1020px;font:16px system-ui;color:#172638}'
            'svg{width:100%}h2{margin-top:2em}text{font:13px system-ui;fill:#405267}'
            'strong{margin-right:2em}p{line-height:1.65}</style><h1>Agent-D · 训练与验收</h1>',
            '<p>每点合并连续 16 批，含停算期，不插值补点。观察期分摊秒数仅计截至当时已发生的驻留时间。'
            '只有两周全部请求自然结清后才能报告最终时延。首期低于一秒的比例仅用于检查抽样变化。</p>']
    arms = list(result["seeds"].items())
    colors = ["#006e79", "#bf5223"]
    for (seed, data), color in zip(arms, colors):
        first = data["first"]
        delay = data["verdict"]["final"]["delay"]
        page.append(f'<p><strong style="color:{color}">{escape(seed)}</strong>'
                    f'两周判定 {escape(data["verdict"]["verdict"])}　'
                    f'结清 {data["verdict"]["final"]["settled"]}/8　'
                    f'最终时延 {str(round(delay, 5))+" 秒" if delay is not None else "不可计算"}　'
                    f'首期抽样 {first["initial_rate"]:.1%} → {first["final_rate"]:.1%}</p>')
    for key, title in (("reward", "平均训练奖励"), ("observed_s", "观察期分摊秒数"),
                       ("stop_rate", "每次调用触发停算的比例"), ("under_one_rate", "未停算且分摊低于一秒的比例"),
                       ("copies", "平均副本总数"), ("single", "平均只有一份副本的阶段数")):
        values = [r[key] for _, data in arms for r in data["windows"]]
        lo, hi = min(values+[0]), max(values+[0])
        if lo == hi:
            hi = lo+1
        page.append(f'<h2>{title}</h2><svg viewBox="0 0 960 248">')
        for j in range(5):
            y = 15+j*48
            page.append(f'<path d="M82 {y}H930" stroke="#d7dee2"/><text x="4" y="{y+5}">'
                        f'{hi-j*(hi-lo)/4:.4g}</text>')
        for j in range(16):
            page.append(f'<text x="{82+56*j}" y="230">{16*(j+1)}</text>')
        for (seed, data), color in zip(arms, colors):
            points = []
            for j, r in enumerate(data["windows"]):
                x, y = 90+56*j, 15+192*(hi-r[key])/(hi-lo)
                points.append(f'{x},{y}')
                page.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}">'
                            f'<title>{escape(seed)} · {r["update"]} · {r[key]:.7g}</title></circle>')
            page.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
        page.append('</svg>')
    page.append('<p>横轴为更新批次。图中没有对数据做额外平滑。快速收敛仍需结合固定开发场景逐项审查。</p></html>')
    return '\n'.join(page)
