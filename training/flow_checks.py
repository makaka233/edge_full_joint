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


def ablation(trial, model, seed):
    cfg = trial.cfg
    arms = {}
    try:
        for enabled, name in ((True, "enabled"), (False, "disabled")):
            model.flow_enabled = enabled
            tag = f"{seed}-{name}-{cfg['updates']:04}"
            trial.meta["current"] = tag
            rows = rollout(trial.dll, trial.pool, model.eval(), cfg["probe_seeds"],
                           cfg["horizon"], 15004, trial.reserve)
            trial.log(tag, dict(kind=name, seed=seed, update=cfg["updates"], **screen(rows)), rows=rows)
            arms[name] = rows
    finally:
        model.flow_enabled = True
    on, off = arms["enabled"], arms["disabled"]
    return dict(enabled=screen(on), disabled=screen(off), paired=progress_between(off, on),
                first_changed=sum(a["steps"][0]["packed"] != b["steps"][0]["packed"]
                                  for a, b in zip(on, off)))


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
                key = [[14802, scene, 0]]
                x, d = sample(agent(cat, routes, seed, flow=True).eval(), [observe(b)], key)
                y, ref = sample(agent(cat, routes, seed).eval(), [observe(a)], key)
                np.testing.assert_array_equal(x[0].action, y[0].action)
                torch.testing.assert_close(d.logp, ref.logp, rtol=0, atol=0)
                b.validate_layout(x[0].action)
                n += 1
            assert b.report().time == a.report().time == 0
    refs = json.loads(REFERENCE.read_bytes())["stopped"]
    for scene in cfg["test_seeds"]:
        with Environment(original, scene, 168, occupancy=True) as env:
            tag = stamp(*env.observe(), env.resources())
            if any(group[str(scene)]["input"] != tag for group in refs.values()):
                raise ArithmeticError("archived first frame differs")
    return dict(matched_initial_actions=n, reference_frames=len(cfg["test_seeds"]), simulation_seconds=0)
