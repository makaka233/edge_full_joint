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


def compare_samples(arms,scenes):
    from training.rollout import pairing, summarize
    for arm in arms.values():
        if [(r['rep'],r['seed']) for r in arm]!=[(j,s) for j in range(8) for s in scenes]:
            raise ValueError("unpaired draws")
        for row in arm:
            if len(row["steps"])!=1 or row!=summarize(row["seed"],row["rep"],row["steps"],1):
                raise ValueError("invalid probe")
    pairing([(r["seed"],r["steps"]) for rows in arms.values() for r in rows])
    on,off = arms["final"],arms["no_location_flow"]
    changed = 0
    for a,b in zip(on,off,strict=True):
        x,y = a["steps"][0],b["steps"][0]
        if x["domain"]!=y["domain"] or x["copies"]!=y["copies"]:
            raise ValueError("position comparison changed support or count")
        for z in (x,y):
            m = unpack(z["packed"])
            if (m.sum(1).tolist()!=z["copies"] or (m>unpack(z["domain"])).any()):
                raise ValueError("probe matrix mismatch")
        changed += int(x["packed"]!=y["packed"])
    good = {k:[screen(rows[j::8])["under_one"] for j in range(8)] for k,rows in arms.items()}
    return dict(success_by_scene=good, rates={k:sum(v)/64 for k,v in good.items()},
                screens={k:screen(v) for k,v in arms.items()}, changed=changed,
                position=progress_between(off,on))


def probes(trial,initial,model,seed):
    """8 paired first calls per scene. No proposal selection or optimizer access."""
    from training.rollout import summarize
    cfg = trial.cfg
    scenes = cfg["probe_seeds"]
    tag = f"{seed}-probes"
    trial.meta["current"] = tag
    ref = json.loads((trial.path/f"{seed}-enabled-0256.json").read_bytes())["rows"]
    arms = {"initial":[], "final":[], "no_location_flow":[]}
    model.eval()
    try:
        for j in range(8):
            for name,net in (("initial",initial),("final",model),("no_location_flow",model)):
                net.location_flow = name!="no_location_flow"
                if j==0 and name=="final":
                    rows = ref
                else:
                    rows = rollout(trial.dll,trial.pool,net,scenes,1,15004+j,trial.reserve)
                arms[name].extend(summarize(r["seed"],j,r["steps"][:1],1) for r in rows)
    finally:
        model.location_flow = True
    result = compare_samples(arms,scenes)
    trial.log(tag,dict(kind="probes",seed=seed,update=256,**result),arms=arms)
    return result


def audit(path,meta):
    """Recompute the frozen assessment and learning diagnostics from saved rows."""
    import hashlib
    from training.rollout import assess, summarize, pairing
    from training.learning import reward
    if meta["state"]!="done":
        raise ValueError("incomplete run")
    cfg = meta["config"]
    calls = sum(meta["observer_checks"].values())
    results = {}
    def read(tag):
        return json.loads((path/(tag+".json")).read_bytes())
    for s in cfg["seeds"]:
        key = str(s)
        tracks,hold = [],[]
        for kind,points,scene_key in (("holdout",[0,256],"test_seeds"),
                                      ("dev",[0]+cfg["checkpoints"],"development_seeds"),
                                      ("enabled",[256],"probe_seeds"),("disabled",[256],"probe_seeds")):
            for u in points:
                record = read(f"{s}-{kind}-{u:04}")
                rows = record["rows"]
                assert [r['seed'] for r in rows]==cfg[scene_key]
                for r in rows:
                    steps = r["steps"]
                    calls += len(steps)
                    assert r==summarize(r["seed"],r["rep"],steps,168 if kind=="holdout" else cfg["horizon"])
                    tracks.append((r["seed"],steps))
                    for t in steps[:168]:
                        m = unpack(t["packed"])
                        domain = unpack(t["domain"])
                        assert m.sum(1).tolist()==t["copies"] and m.any(1).all() and (m<=domain).all()
                        assert domain.sum(1).tolist()==t["support"]
                assert all(record["metrics"][k]==v for k,v in screen(rows).items())
                if kind=="holdout":
                    hold.append(rows)
        pairing(tracks)
        verdict = assess(*hold,cfg["test_seeds"])
        assert verdict==meta["assessment"][key]
        probes_data = read(f"{s}-probes")["arms"]
        sample = compare_samples(probes_data,cfg["probe_seeds"])
        assert sample==meta["sampling"][key]
        calls += 8*(3*8-1)
        last,windows = {},[]
        for u in range(1,257):
            if u%16==1:
                group = []
            log = read(f"{s}-train-{u:04}")
            assert len(log["transitions"])==4-int(u%8==0)
            for offset,step in enumerate(log["transitions"]):
                assert len(step)==cfg["lanes"]
                for i,r in enumerate(step):
                    prior = last.get(i)
                    if prior is None:
                        assert r["period"]==1
                    else:
                        assert r["seed"]==prior["seed"] and r["period"]==prior["period"]+1
                    assert ("previous_advantage_delta" in r)==(offset==0 and prior is not None)
                    assert r["reward"]==reward(r["delta"],r["risk"])
                    assert r["terminal"]==(r["risk"] or r["settled"]) and r["risk"]==bool(r["reason"])
                    m = unpack(r["packed"])
                    assert m.any(1).all() and m.sum(1).tolist()==r["copies"]
                    assert hashlib.sha256(m.tobytes()).hexdigest()==r["sha256"]
                    assert all(1<=k<=n<=32 for k,n in zip(r["copies"],r["support"],strict=True))
                    assert 0<=r["tail_calls"]<=3 and (r["period"]==168 or not r["tail_calls"])
                    calls += 1+r["tail_calls"]
                    last[i] = None if r["terminal"] else r
                    group.append(r)
            if u%16==0:
                copies = np.array([r["copies"] for r in group])
                support = np.array([r["support"] for r in group])
                windows.append(dict(update=u,decisions=len(group),
                    reward=sum(r["reward"] for r in group)/len(group),
                    stop_rate=sum(r["risk"] for r in group)/len(group),
                    under_one=sum(not r["risk"] and r["delta"]<r["arrivals"] for r in group)/len(group),
                    observed_s=sum(r["delta"] for r in group)/sum(r["arrivals"] for r in group),
                    copies=float(copies.sum(1).mean()),stage_copies=copies.mean(0).tolist(),
                    stage_support=support.mean(0).tolist(),forced_one=(support==1).mean(0).tolist(),
                    single=(copies==1).mean(0).tolist()))
        flags = []
        if verdict["verdict"]!="passed":
            flags.append(verdict["verdict"])
        if sample["rates"]["final"]<=sample["rates"]["initial"]:
            flags.append("sample_success_not_improved")
        if any(r["delay"] is not None and r["delay"]>=1 for r in hold[1]):
            flags.append("slow_settled_scene")
        results[key] = dict(verdict=verdict,sampling=sample,concerns=flags,windows=windows)
    assert calls==meta["calls"]<=meta["planned_max"]<=22800
    return dict(commit=meta["version"]["commit"],calls=calls,results=results,
                conclusion="unmet_or_incomplete" if any(r["concerns"] for r in results.values())
                else "review_learning_curves_and_long_term_risk")
