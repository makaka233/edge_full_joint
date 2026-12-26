"""Replay completed REBUILD173 updates offline. No rollout or optimization.

python -B -m research.REBUILD173.milestones RUN_DIR --through 5
Stop reading the event stream at that update. Only write milestoneNNN.json.
On later calls reuse verified task replays from the same script and run.
"""
import argparse
import json
from pathlib import Path

# Sets thread limits and low priority before importing NumPy and torch.
from .pause_review import Action, AgentD, check, digest, np, task_stats, torch
from agents.deployment.learner import contrast_score
from agents.deployment.physics import SPLITS


PROBE = (1, 25, 49, 73, 97, 121, 145, 168)
GROUPS = ["dispatch", "link_flow", "busy", "residual"]
LENGTH = 168
SCALE = 1.e8


def events_through(path, n):
    records = []
    with (path / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            records.append(r)
            check(r["event"] != "aborted", "aborted segment in this prefix")
            if r["event"] == "updated" and r["task"] == n:
                break
    for event in ("task_start", "settled", "update_start", "updated"):
        ids = [r["task"] for r in records if r["event"] == event]
        check(ids == list(range(1, n + 1)), f"incomplete {event} sequence")
    check(sum(r["event"] == "gradient" for r in records) == n, "gradient count")
    return records


def load_models(path, records, n):
    models, snapshots = [], []
    steps = {"actor_opt": 0, "physics_opt": 0, "value_opt": 0}
    updates = [r for r in records if r["event"] == "updated"]
    trials = iter(r for r in records if r["event"] == "candidate")
    for i in range(n + 1):
        file = path / (f"task{i:03d}.pt" if i else "init.pt")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ckpt = torch.load(file, map_location="cpu", weights_only=True)
        meta = ckpt["meta"]
        cfg = meta["settings"]
        check(ckpt["task"] == i and meta["mode"] == "train", "checkpoint identity")
        if not i:
            base = meta
            check(cfg["periods"] == LENGTH and cfg["request_scale"] == SCALE
                  and not cfg["cost_control"] and not cfg["physical_control"], "unsupported objective")
        for key in ("run", "seed", "settings", "dll_sha256"):
            check(meta[key] == base[key], f"{key} changed")
        model = AgentD()
        model.load_state_dict(ckpt["model"], strict=True)
        check(all(torch.isfinite(w).all() for w in model.parameters()), "nonfinite model")
        accepted = False
        attempts = []
        if i:
            for k in range(cfg["checks"]):
                trial = next(trials)
                check(trial["index"] == k + 1, "candidate sequence")
                attempts.append(trial)
                if trial["accepted"]:
                    accepted = True
                    steps["actor_opt"] += 1
                    steps["physics_opt"] += int(trial["physics_scale"] > 0)
                    break
            steps["value_opt"] += 1
            check(accepted == updates[i - 1]["accepted"], "candidate/update mismatch")
        for key, count in steps.items():
            state = ckpt[key]["state"]
            check({int(item["step"]) for item in state.values()} == ({count} if count else set()),
                  f"step mismatch in {file.name} {key}")
        change = {}
        if i:
            for key in ("actor", "physics", "critic"):
                old, new = (torch.nn.utils.parameters_to_vector(getattr(m, key).parameters()).double()
                            for m in (models[-1], model))
                step = (new - old).norm().item()
                change[key] = dict(l2=step, relative=step / old.norm().item())
        models.append(model.eval())
        snapshots.append(dict(task=i, revision=meta["revision"], sha256=digest(file),
                              optimizer_steps=steps.copy(), change=change, candidates=attempts))
    check(next(trials, None) is None, "extra trial")
    return models, snapshots


def inputs(path, task, period, routes, units):
    with np.load(path / f"task{task:03d}_period{period:03d}.npz") as z:
        obs = dict(z)
    obs.pop("cost")
    y = torch.from_numpy(obs.pop("feedback")).float() / units
    obs.update(routes=routes, t=period - 1)
    act = Action(**{k: obs.pop(k) for k in ("layout", "order", "masks", "logits")})
    order, bits, ids = act.unpack()
    logits = torch.from_numpy(act.logits)[ids].double()
    p = logits.sigmoid()
    return obs, act, y, order[ids].numpy(), logits, bits[ids].double() - p, p * (1 - p)


def crossed_replay(model, other_actor, obs, act):
    """Evaluate both actors with exactly the same frozen physical features.

    The resource key projection belongs to the actor. Capture its *input*,
    not its projected keys. Hooks read values only and are removed on return.
    """
    values = {}

    def keep_resources(module, args):
        values["resources"] = args[0]

    def cross(module, args):
        keys = other_actor.key(values["resources"]).T
        values["p"] = other_actor(*args[:-1], keys)[0].double().sigmoid()

    with model.actor.key.register_forward_pre_hook(keep_resources), \
            model.actor.register_forward_pre_hook(cross):
        ell, v, dc, m, d = model.replay(obs, act, values=True)
    return ell.double(), v.double(), dc.double(), m, d, values["p"]


def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def detrend(z):
    t = np.arange(len(z)) - (len(z) - 1) / 2
    return z - z.mean() - t * ((t @ z) / (t @ t))


def summarize_critic(g, values, v_errors, q_errors):
    v = np.asarray(values)
    zero = np.mean(g ** 2)
    return dict(mean_v=v.mean(), mean_g=g.mean(), v_over_g=v.mean() / g.mean(),
                bias=(v - g).mean(), corr=corr(v, g), linear_time_residual_corr=corr(detrend(v), detrend(g)),
                v_mse_vs_zero=np.mean(v_errors) / zero, conditional_mse_vs_zero=np.mean(q_errors) / zero,
                v_by_third=v.reshape(3, -1).mean(1).tolist(),
                g_by_third=g.reshape(3, -1).mean(1).tolist(), v_by_period=v.tolist())


def shift(delta):
    """Probabilities in natural units. All free positions weighted equally."""
    mean, mad, second = delta.mean(), np.abs(delta).mean(), np.mean(delta ** 2)
    return dict(mean=mean, mean_abs=mad, centered_rms=delta.std(), rms=np.sqrt(second),
                direction_ratio=abs(mean) / mad if mad else None,
                up_fraction=np.mean(delta > 0), down_fraction=np.mean(delta < 0),
                common_energy=mean ** 2 / second if second else None)


def grouped(ids, values, n, energy):
    num = np.bincount(ids, minlength=n)
    total = np.bincount(ids, weights=values, minlength=n)
    mean = np.divide(total, num, out=np.zeros(n), where=num > 0)
    return dict(counts=num.tolist(), centered_group_means=mean.tolist(),
                energy_share=(mean @ total / energy) if energy else None)


def summarize_actor(positions, changes, actor_only):
    e = np.concatenate(positions)
    d = np.concatenate(changes)
    a = np.concatenate(actor_only)
    centered = np.concatenate([v - v.mean() for v in changes])
    energy = centered @ centered
    return dict(free=len(e), joint=shift(d), actor_component=shift(a),
                physics_component=shift(d - a),
                within_period_rms=np.sqrt(energy / len(d)),
                within_period_energy=energy / (d @ d) if d @ d else None,
                stage=grouped(e // 32, centered, 22, energy),
                node=grouped(e % 32, centered, 32, energy))


def compare(path, task, models, costs, grad):
    old, new = models[task - 1:task + 1]
    routes = np.load(path / f"task{task:03d}_routes.npy")
    g = np.cumsum(costs[::-1])[::-1] / SCALE
    positions, changes, actor_only = [], [], []
    critics = [([], [], []), ([], [], [])]
    scores, penalties, mse = [], [], []
    max_error = 0.
    for period, gt in enumerate(g, 1):
        obs, act, y, e, logits, a, var = inputs(path, task, period, routes, old.physics.encoder.units)
        check(len(e) > 0, "no free decisions")
        before = crossed_replay(old, new.actor, obs, act)
        after = crossed_replay(new, old.actor, obs, act)
        max_error = max(max_error, (before[0] - logits).abs().max().item())
        check(max_error < 2.e-5, "policy replay mismatch")
        p00, p11 = before[0].sigmoid(), after[0].sigmoid()
        p10, p01 = before[-1], after[-1]
        positions.append(e)
        changes.append((p11 - p00).numpy())
        actor_only.append(((p10 - p00 + p11 - p01) / 2).numpy())
        for stats, (_, v, dc, m, d, _) in zip(critics, (before, after)):
            stats[0].append(float(v.mean()))
            stats[1].append(float((v - gt).square().mean()))
            stats[2].append(float((v + a * dc - gt).square().mean()))
        m, d = before[3:5]
        scores.append(contrast_score(m, d, y, a, var).numpy())
        penalties.append([float(part.mean()) for part in
                          (var[:, None] * d.square()).split(SPLITS, dim=1)])
        mse.append([float((r[3] + a[:, None] * r[4] - y).square().mean())
                    for r in (before, after)])
        del before, after
    pre, post = [summarize_critic(g, *s) for s in critics]
    scores, penalties = np.array(scores), np.array(penalties)
    check(np.allclose(grad["contrast_scores"], scores.mean(0), atol=1.e-7, rtol=1.e-4),
          "physical score replay")
    check(np.isclose(pre["mean_v"], grad["mean_value"], atol=1.e-6, rtol=1.e-4),
          "critic replay")
    check(np.isclose(np.mean(critics[0][2]), grad["conditional_mse"]), "conditional mse replay")
    physics = dict(score=scores.mean(0).tolist(), penalty=penalties.mean(0).tolist(),
                   alignment=(scores + penalties).mean(0).tolist(),
                   period_positive_fraction=(scores > 0).mean(0).tolist(),
                   physical_mse_pre_post=np.mean(mse, axis=0).tolist())
    return dict(max_logit_error=max_error, critic_pre=pre, critic_post=post, physics=physics,
                actor=summarize_actor(positions, changes, actor_only))


def fixed_probe(path, models, costs):
    """Same task-2 prefixes across versions. This is an in-sample comparison."""
    routes = np.load(path / "task002_routes.npy")
    rows, changes, elements = [], [[] for _ in models], []
    g = np.cumsum(costs[::-1])[::-1] / SCALE
    for t in PROBE:
        obs, act, y, e, _, a, var = inputs(path, 2, t, routes, models[0].physics.encoder.units)
        elements.append(e)
        baseline = models[1].replay(obs, act, values=True)[3]
        line = []
        for i, model in enumerate(models):
            ell, v, dc, m, d = model.replay(obs, act, values=True)
            p = ell.double().sigmoid().numpy()
            if i == 0:
                init = p
            changes[i].append(p - init)
            mse = (m + a[:, None] * d - y).square().mean()
            score = contrast_score(baseline, d, y, a, var)
            line.append([float(v.mean()), float(mse), float(dc.abs().mean()), *score.tolist()])
        rows.append(line)
    per_version = []
    for i, averages in enumerate(np.mean(rows, axis=0)):
        x = changes[i]
        dp = np.concatenate(x)
        per_version.append(dict(version=i, mean_v=averages[0], mse=averages[1],
                                mean_abs_dg=averages[2], score=averages[3:].tolist(),
                                from_init=shift(dp),
                                step=shift(dp - np.concatenate(changes[i - 1])) if i else None,
                                centered_within_period_rms=np.concatenate([c - c.mean() for c in x]).std()))
    return dict(task=2, periods=PROBE, free=sum(map(len, elements)),
                mean_g=g[np.array(PROBE) - 1].mean(), snapshots=per_version)


def window(tasks):
    q = np.array([task["replay"]["physics"]["score"] for task in tasks])
    g = np.array([task["gradient"]["mean_mc"] for task in tasks])
    v = np.array([task["gradient"]["mean_value"] for task in tasks])
    a = [task["replay"]["actor"]["joint"] for task in tasks]
    return dict(first=tasks[0]["task"], through=tasks[-1]["task"], n=len(tasks),
                arrivals=sum(t["count"] for t in tasks),
                pooled_delay=sum(t["area"] for t in tasks) / sum(t["count"] for t in tasks),
                median_task_delay=np.median([t["delay"] for t in tasks]),
                max_boundary_pending=max(t["pending_quantiles"][-1] for t in tasks),
                large_period_count=sum(t["large"] for t in tasks),
                mean_g=g.mean(), mean_v=v.mean(), v_over_g=v.mean() / g.mean(),
                conditional_mse_vs_zero=sum(t["gradient"]["conditional_mse"] for t in tasks)
                                        / sum(t["zero_mse"] for t in tasks),
                mean_within_task_corr=np.mean([t["replay"]["critic_pre"]["corr"] for t in tasks])
                                      if all(t["replay"]["critic_pre"]["corr"] is not None for t in tasks)
                                      else None,
                score=q.mean(0).tolist(), positive_tasks=(q > 0).sum(0).tolist(),
                min_score=q.min(0).tolist(), max_score=q.max(0).tolist(),
                mean_signed_dp=np.mean([z["mean"] for z in a]),
                mean_abs_dp=np.mean([z["mean_abs"] for z in a]),
                direction_ratio=[z["direction_ratio"] for z in a],
                common_energy=[z["common_energy"] for z in a],
                within_period_energy=[t["replay"]["actor"]["within_period_energy"] for t in tasks])


def reuse(path, n, code):
    for file in sorted(path.glob("milestone[0-9][0-9][0-9].json"), reverse=True):
        if int(file.stem[-3:]) <= n:
            result = json.loads(file.read_text(encoding="utf8"))
            if result.get("code") == code:
                return {t["task"]: t for t in result["tasks"]}
    return {}


@torch.no_grad()
def run(path, n):
    check(2 <= n <= 999, "require at least two complete tasks")
    torch.set_num_threads(1)
    records = events_through(path, n)
    models, snapshots = load_models(path, records, n)
    code = {f.name: digest(f) for f in (Path(__file__), Path(__file__).with_name("pause_review.py"),
                                      *sorted(Path("agents/deployment").glob("*.py")))}
    cache = reuse(path, n, code)
    tasks, all_costs = [], []
    for i in range(1, n + 1):
        stats = task_stats(path, i, records)
        costs = np.array([r["cost"] for r in records if r["event"] == "period" and r["task"] == i])
        all_costs.append(costs)
        settled = next(r for r in records if r["event"] == "settled" and r["task"] == i)
        check(np.isclose(stats["delay"], settled["mean_delay_s"], rtol=1.e-9), "settled delay")
        hashes = [s["sha256"] for s in snapshots[i - 1:i + 1]]
        hashes.append(digest(path / f"task{i:03d}_routes.npy"))
        previous = cache.get(i)
        if (previous and previous["input_hashes"] == hashes and previous["gradient"] == stats["gradient"]
                and previous["sha256_of_trace_hashes"] == stats["sha256_of_trace_hashes"]):
            result = previous["replay"]
        else:
            print(f"Replaying complete task {i}/{n}", flush=True)
            result = compare(path, i, models, costs, stats["gradient"])
        stats.update(replay=result, input_hashes=hashes)
        tasks.append(stats)
    probe = fixed_probe(path, models, all_costs[1])
    windows = [window(tasks[lower:min(upper, n)]) for lower, upper in
               [(0, 2), (2, 5), (5, 10), (10, n)] if lower < n]
    record = dict(through=n, code=code, group_order=GROUPS, snapshots=snapshots, tasks=tasks,
                  fixed_probe=probe, windows=windows, cumulative=window(tasks), notes=[
                      "Pre scores use the behavior policy before training on this task. Post scores and "
                      "the fixed task-2 probe use recorded inputs, not trajectories under the new policy.",
                      "Critic V correlations use period means vs normalized remaining cost. Detrending "
                      "removes linear time only. MSE ratios are not estimated policy gradient variances.",
                      "Physical score = alignment minus penalty. Each group averages over its coordinates, "
                      "free positions, then periods. Probe uses task-2 behavior m and p for all versions.",
                      "Shift units are probabilities. Actor and physics contributions average both orders "
                      "of swapping modules. Component means add, their RMS values need not.",
                      "Within-period energy removes each period mean. Stage and node shares separately use "
                      "that centered energy. Identities are indexed from zero, weighted by observed free "
                      "counts. These overlapping shares are descriptive, not causal or independent.",
                      "Task windows are sequential and policies change. Counts of positive task means are "
                      "descriptive. No independent replications, generalization or policy improvements implied."
                  ])
    out = path / f"milestone{n:03d}.json"
    tmp = out.with_suffix(".json.part")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(out)
    print(out)
    print(json.dumps(record["cumulative"], allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    run(args.run, args.through)
