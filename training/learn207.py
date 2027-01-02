"""Episode score-function training on the same physical loop as the controls.

The raw per-episode return is minus the sum of all completion delays in
seconds. The estimator applies two bounded transforms before SGD, so it is
biased for the raw objective. Reports and paired evaluations never apply
these transforms. A checkpoint denotes one whole batch, including no-ops.
"""
import copy
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from agents.joint207 import Policy


_LR = .05
_CHUNK = 256


def _write(path, row):
    def native(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False, ensure_ascii=False, default=native) + "\n")


def _seed(seed, stream, i):
    # Odd increments generate a permutation modulo 2**30. The low two
    # bits separate system/action and training/evaluation streams.
    x, y = np.random.SeedSequence([seed, stream]).generate_state(2)
    word = (int(x) + (int(y) | 1) * i) % (1 << 30)
    return (word << 2) | stream


class Rollout:
    """Accumulate score gradients, never optimize inside a physical episode."""
    def __init__(self, policy, training):
        self.p = policy
        self.training = training
        self.pending = defaultdict(list)
        self.size = 0
        self.calls = dict.fromkeys("DST", 0)
        self.logp = dict.fromkeys("DST", 0.)
        self.probes = {}
        if training:
            policy.zero_grad(set_to_none=True)

    def _boundary(self, agent, fn, o):
        probe = self.training and agent not in self.probes
        if probe:
            state = torch.get_rng_state()
        with torch.set_grad_enabled(self.training):
            action, lp = fn(o)
            self.calls[agent] += 1
            self.logp[agent] += lp.item()
            if self.training:
                lp.backward()
            if probe:
                self.probes[agent] = (state, copy.deepcopy(o), copy.copy(action), lp.item())
        return action

    def deploy(self, o):
        return self._boundary("D", self.p.deploy, o)

    def trigger(self, o):
        return self._boundary("T", self.p.trigger, o)

    @torch.no_grad()
    def dispatch(self, stage, nodes, features):
        self.calls["S"] += 1
        if len(nodes) == 1:  # deterministic zero score
            return int(nodes[0])
        node, logp = self.p.dispatch(stage, nodes, features)
        self.logp["S"] += logp.item()
        if self.training:
            # The simulator reuses its feature buffer at the very next event.
            x = features.copy()
            if "S" not in self.probes:
                self.probes["S"] = (x, self.p.dispatch_logits(x).double().softmax(0))
            self.pending[len(nodes)].append((x, int(np.flatnonzero(nodes == node)[0])))
            self.size += 1
            if self.size >= _CHUNK:
                self.flush()
        return node

    @torch.enable_grad()
    def flush(self):
        # No parameter changes between sampling and this batched score replay.
        for pairs in self.pending.values():
            x, idx = zip(*pairs)
            lp = self.p.dispatch_logits(np.stack(x)).double().log_softmax(-1)
            lp[torch.arange(len(idx)), torch.tensor(idx)].sum().backward()
        self.pending.clear()
        self.size = 0

    def gradients(self, agents):
        self.flush()
        return {a: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                              for p in getattr(self.p, a.lower()).parameters()]).double()
                for a in agents}


def _trigger_prob(action, lp):
    return math.exp(lp) if action else -math.expm1(lp)


@torch.no_grad()
def _change(p, probes):
    """One fixed pre-action state per head. D uses common-random-number Hamming."""
    out = {}
    with torch.random.fork_rng(devices=[]):
        for a, probe in probes.items():
            if a == "S":
                x, old = probe
                now = p.dispatch_logits(x).double().softmax(0)
                out["S_tv"] = (now - old).abs().sum().item() / 2
                continue
            state, o, old, lp = probe
            torch.set_rng_state(state)
            if a == "D":
                out["D_changed_fraction"] = float((p.deploy(o)[0] != old).mean())
            else:
                new, new_lp = p.trigger(o)
                out["T_tv"] = abs(_trigger_prob(old, lp) - _trigger_prob(new, new_lp.item()))
    return out


def _influence(score, cost, baseline):
    """Soft-sign cost residual at one second and unit-ball score projection."""
    error = cost - baseline
    scale = error / math.hypot(1., error)
    norm = score.norm().item()
    if not math.isfinite(norm):
        raise FloatingPointError("nonfinite score")
    return scale * score / max(1., norm), dict(score_norm=norm, residual_s=error,
                                               bounded_cost=scale, raw_norm=abs(error) * norm)


@torch.no_grad()
def _step(p, agents, items):
    q = sum(n for n, _ in items)
    deltas = {}
    for a in agents:
        params = list(getattr(p, a.lower()).parameters())
        before = parameters_to_vector(params)
        grad = sum((n / q) * z[a] for n, z in items)
        if not grad.isfinite().all():
            raise FloatingPointError("nonfinite gradient")
        for v, g in zip(params, grad.split([v.numel() for v in params])):
            v.add_(g.view_as(v).to(v), alpha=-_LR)
        deltas[a] = (parameters_to_vector(params) - before).double().norm().item()
    return deltas


def _summary(rows):
    q = sum(r["all_requests"] for r in rows)
    return dict(episodes=len(rows), requests=q, stable=sum(int(r["stable"]) for r in rows),
                delay_ms=-1000. * sum(r["raw_reward"] for r in rows) / q,
                wall_s=sum(r["wall_s"] for r in rows))


def _run(folder, sha, p, agents, steps, seed, phase, attempt, index):
    from training.physical207 import episode

    training = phase == "train"
    system = _seed(seed, 0 if training else 2, index)
    action = _seed(seed, 1 if training else 3, index)
    torch.manual_seed(action)
    p.train(training)
    policy = Rollout(p, training)
    name = f"{phase}_{attempt:06d}_{index:06d}_s{system}"
    start = time.perf_counter()
    report = episode(system, steps, "resource", folder / name, sha,
                     policy=policy, train_agents=agents, trigger="periodic")
    q, cost = int(report["all_requests"]), float(report["delay_ms"]) / 1000.
    meta = report.get("meta", {})
    raw = float(report.get("raw_reward", -q * cost))
    if (q <= 0 or meta.get("open", 0) or not math.isfinite(cost) or cost < 0
            or not meta.get("numeric_pass", True) or not math.isclose(raw, -q * cost)
            or any(r["arrivals"] != r["done"] for r in report.get("businesses", []))):
        raise ValueError("incomplete physical episode or invalid numerical accounting")
    scores = policy.gradients(agents) if training else None
    row = dict(attempt=attempt, phase=phase, system=system, action_seed=action,
               folder=name, all_requests=q, delay_ms=cost * 1000., raw_reward=raw,
               tape=report.get("tape"), horizon=report.get("horizon"),
               seconds=report["seconds"], decisions=report["decisions"],
               stable=bool(report["stable"]), calls=policy.calls, logp=policy.logp,
               wall_s=time.perf_counter() - start)
    _write(folder / "episodes.jsonl", row)
    return row, scores, policy.probes


def train(folder, sha, agents, seed, steps, updates, batch, eval_every):
    """Run at most updates batch steps. Only actual parameter changes count."""
    if (not agents or set(agents) - set("DST") or len(set(agents)) != len(agents)
            or steps < 2 or min(updates, batch, eval_every) < 1 or seed < 0):
        raise ValueError("require a nonempty subset of DST, steps>=2 and positive budgets")
    folder.mkdir(parents=True, exist_ok=False)
    cfg = dict(sha=sha, agents=agents, seed=seed, steps=steps, attempts=updates,
               batch=batch, eval_every=eval_every, s_chunk=_CHUNK, lr=_LR,
               objective="raw_reward = -sum(T_q seconds); formal delay = -sum(raw_reward)/sum(Q)",
               estimate="sum_i (Q_i/sum Q) * e_i/hypot(1,e_i) * score_i/max(1,norm(score_i))",
               bias="Both nonlinearities bias the score gradient. Large costs and large scores saturate.",
               baseline="previous batch median delay in seconds, initially zero",
               control="resource deployment, fixed dispatcher and periodic trigger for inactive agents")
    _write(folder / "training.json", cfg)
    start = time.perf_counter()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            p = Policy()
            baseline = 0.
            effective = 0
            counts = dict.fromkeys(("train", "evaluation", "without_worst"), 0)
            panel = {}

            def save(attempt):
                torch.save(dict(config=cfg, model=p.state_dict(), attempt=attempt,
                                effective=effective, baseline=baseline),
                           folder / f"step_{attempt:06d}.pt")

            def evaluate(model, phase, attempt):
                rows = [_run(folder, sha, model, agents, steps, seed, phase, attempt, i)[0]
                        for i in range(batch)]
                for r in rows:
                    key = r["system"]
                    identity = (r["all_requests"], r["horizon"], r["tape"])
                    if panel.setdefault(key, identity) != identity:
                        raise ValueError("unpaired evaluation stream")
                counts[phase] += len(rows)
                result = _summary(rows)
                _write(folder / "evaluation.jsonl", dict(attempt=attempt, effective=effective,
                                                         phase=phase, **result))
                return result

            save(0)
            latest = evaluate(p, "evaluation", 0)
            for attempt in range(1, updates + 1):
                tick = time.perf_counter()
                rows, items, probes, influence = [], [], [], []
                for j in range(batch):
                    index = (attempt - 1) * batch + j
                    r, score, probe = _run(folder, sha, p, agents, steps, seed,
                                            "train", attempt, index)
                    counts["train"] += 1
                    rows.append(r)
                    probes.append(probe)
                    vector, info = {}, {}
                    for a in agents:
                        vector[a], info[a] = _influence(score[a], r["delay_ms"] / 1000., baseline)
                    items.append((r["all_requests"], vector))
                    influence.append(dict(system=r["system"], agents=info))
                q = sum(n for n, _ in items)
                for item, (n, vector) in zip(influence, items):
                    item["request_weight"] = n / q
                    item["gradient_norm"] = {a: (n / q) * v.norm().item() for a, v in vector.items()}
                worst = int(np.argmax([r["delay_ms"] for r in rows]))
                audit = attempt % eval_every == 0 or attempt == updates
                shadow = copy.deepcopy(p) if audit and batch > 1 else None
                delta = _step(p, agents, items)
                changed = any(v > 0 for v in delta.values())
                effective += int(changed)
                update = dict(attempt=attempt, effective=effective, changed=changed,
                              delta_l2=delta, baseline_s=baseline, influence=influence,
                              highest_delay_system=rows[worst]["system"], **_summary(rows))
                baseline = float(np.median([r["delay_ms"] for r in rows])) / 1000.
                save(attempt)
                update["update_wall_s"] = time.perf_counter() - tick
                update["policy_changes"] = [_change(p, probe) for probe in probes]
                if audit:
                    latest = evaluate(p, "evaluation", attempt)
                    if shadow is not None:
                        _step(shadow, agents, items[:worst] + items[worst+1:])
                        update["counterfactual_delta_l2"] = (
                            parameters_to_vector(shadow.parameters()).detach()
                            - parameters_to_vector(p.parameters()).detach()).double().norm().item()
                        other = evaluate(shadow, "without_worst", attempt)
                        update["effect_on_eval_ms"] = latest["delay_ms"] - other["delay_ms"]
                update["total_wall_s"] = time.perf_counter() - tick
                _write(folder / "updates.jsonl", update)
            elapsed = time.perf_counter() - start
            out = dict(sha=sha, attempts=updates, effective=effective, physical_episodes=counts,
                       last_evaluation=latest, total_wall_s=elapsed,
                       wall_s_per_effective=elapsed / effective if effective else None)
            _write(folder / "summary.json", out)
            return out
    finally:
        torch.set_num_threads(threads)
