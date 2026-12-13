"""Supplementary read-only checks. No native steps, optimizer steps or result selection."""
import os

import numpy as np
import torch

from edge_d.graph_action import FeasibleHead
from .environment_b import dump, table
from .environment_b_design import resources
from .environment_b_pair import H, require
from .urban_dst_policy import Policy, sha
from .urban_dst_review import _json, _mmap
from .urban_profile import city_profile


def verify_samples(root, hw, plan, decisions):
    raw = (_mmap(root/(k+".npy")) for k in ("requests", "ticks", "nodes", "ends"))
    batch, ticks, nodes, end = raw
    first = np.array([chain[0] for chain in hw["services"]])
    summary = []
    ring = np.empty((32768, 3), int)
    cursor = 0
    for t, row in enumerate(_json(root, "scheduler")):
        a = _mmap(root/f"samples_{t}.npy")
        require(sha(a) == row["sample_bytes"] and len(a) == row["selected"], "S reservoir hash")
        rid, k, period = a["owner"], a["stage"], a["dispatch_period"]
        j = k-first[batch["service"][rid]]
        require(((0 <= j) & (j < 3)).all(), "Invalid S stage index")
        sent = ticks[rid, j, 0]
        nxt = np.where(j < 2, ticks[rid, np.minimum(j+1, 2), 0], 0.)
        closed = np.where(nxt > 0, nxt, np.abs(end[rid]))
        late = (nxt == 0) & (end[rid] < 0)
        expected = (sent-closed-10.*late).astype(np.float32)
        require((sent > 0).all() and (closed >= sent).all()
                and ((closed > t*H) & (closed <= (t+1)*H)).all(), "Wrong stage settlement")
        for actual, wanted in ((period, np.ceil(sent/H)-1),
                               (a["policy_version"], period),
                               (a["mask"], plan[period, k]),
                               (a["action"]+1, nodes[rid, j]),
                               (a["reward"], expected),
                               (a["timed_out"], late), (a["terminal"], nxt == 0),
                               (a["next_mask"][nxt > 0], plan[t, k[nxt > 0]+1])):
            np.testing.assert_array_equal(actual, wanted)
        ring[(cursor+np.arange(len(a))) % len(ring)] = np.column_stack((rid, k, period))
        cursor += len(a)
        ix = np.array(row["replay_indices"])
        require(len(ix) == 64 and ((ix >= 0) & (ix < min(cursor, len(ring)))).all(), "Replay indices")
        np.testing.assert_array_equal(ring[ix], row["drawn_sources"])
        if t+1 < len(plan):
            require(row["after_sha256"] == decisions[t+1]["s_sha256"], "Stale S version")
        summary.append(dict(gs=t+1, checked=len(a), terminal=int((nxt == 0).sum()),
                            timeout=int(late.sum()), prior=int((period < t).sum()), draws=len(ix)))
    return summary


def _timeout_resources(nodes, ticks, end):
    # This is the location at cancellation. It does not identify a causal bottleneck.
    lost = end < 0
    dispatched = (nodes[lost] > 0).sum(1)
    cpu = (ticks[lost, :, 1] > 0).sum(1)
    return dict(expired_wireless=int((dispatched == 0).sum()),
                expired_wired=int((dispatched > cpu).sum()),
                expired_cpu=int(((cpu == dispatched) & (cpu > 0)).sum()))


def _calendar_check(hw, policy, x, mu, util, counts, decisions):
    """Incompatible clocks are permissible only as offline sensitivity tests.

    Keep the first weight version throughout. Vary the calendar argument to
    both the clock features and the GRU, leaving the lag itself unchanged.
    """
    def scores(history, clock):
        return policy.d(hw, counts[:history], util[:history], x[history-1],
                        decisions[clock]["step"]).detach().numpy()

    rows = []
    for t in range(1, 9):
        recorded = scores(t, t)
        np.testing.assert_array_equal(recorded, mu[t])
        r = dict(gs=t+1)
        for name, m in (("actual", recorded), ("clock_at_gs2", scores(t, 1)),
                        ("history_at_gs2", scores(1, t))):
            r[name+"_mean"] = float(m.mean())
            r[name+"_positive"] = int((m > 0).sum())
        rows.append(r)
    return rows


def _plot(out, rows):
    os.environ["MPLCONFIGDIR"] = str(out/"plot_cache")
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 8), layout="constrained")
    charts = fig.subplots(3, 1, sharex=True)
    x = np.arange(1, 11)
    def draw(ax, key, color, name, mark):
        ax.plot(x, [r[key] for r in rows], marker=mark, lw=1.6, ms=5,
                color=color, label=name)
    draw(charts[0], "reward", "#184b74", "Original reward by arrival cohort", "o")
    draw(charts[1], "completed_ms", "#238169", "Completed", "o")
    draw(charts[1], "penalized_ms", "#b53c19", "All requests incl. timeouts", "s")
    draw(charts[2], "mean_replicas", "#8f3c6f", "Mean output (offline only)", "x")
    draw(charts[2], "sampled", "#3771a2", "Sampled proposal", "s")
    draw(charts[2], "replicas", "#1e744b", "Installed", "+")
    for ax, label in zip(charts, ("Raw reward", "E2E (ms)", "Replicas")):
        ax.grid(alpha=.22)
        ax.set_ylabel(label)
        ax.set_xticks(x)
        ax.axvline(9.5, ls="--", color=".45", lw=1)
        ax.legend(loc="best", frameon=False, ncol=3, fontsize=9)
        ax.margins(y=.17)
    charts[-1].set_xlabel("GS (7,200 s each)     |     Dashed line marks the only D/T update")
    fig.suptitle("Urban integration check   /   10 consecutive periods   /   no smoothing")
    fig.savefig(out/"raw.png", dpi=145)


def evidence(root, out):
    hw = city_profile()["hardware"]
    d, c = _json(root, "decisions"), _json(root, "cohorts")
    ticks, nodes, end = (_mmap(root/(k+".npy")) for k in ("ticks", "nodes", "ends"))
    with np.load(root/"matrices.npz", allow_pickle=False) as z:
        x, y, mu, sampled, util, counts = (z[k] for k in (
            "installed", "candidate", "mean", "latent", "utilization", "counts"))
    samples = verify_samples(root, hw, x, d)
    head = FeasibleHead(*resources(hw))
    initial = Policy()
    rows, layouts = [], []
    start = 0
    for t, row in enumerate(d):
        for a, field in ((x, "installed"), (y, "candidate"), (mu, "mean"), (sampled, "latent")):
            require(sha(a[t]) == row[field+"_sha256"], "Changed "+field)
        draw = torch.randn((28, 32), generator=initial.d_rng, dtype=torch.float64)
        z = torch.from_numpy(mu[t]).double().add_(draw, alpha=.5).numpy()
        np.testing.assert_array_equal(z, sampled[t])
        np.testing.assert_array_equal(head.solve(z).matrix, y[t])
        mean = head.solve(mu[t]).matrix
        layouts.append(mean)
        sl = slice(start, start+c[t]["arrived"])
        start = sl.stop
        lost = _timeout_resources(nodes[sl], ticks[sl], end[sl])
        require(sum(lost.values()) == c[t]["timeouts"], "Unclassified expiration")
        rows.append(dict(**c[t], command=row["command"], replicas=int(x[t].sum()),
                         sampled=int(y[t].sum()), mean_replicas=int(mean.sum()),
                         mean_positive=int((mu[t] > 0).sum()),
                         mean_sample_bits=int((mean != y[t]).sum()),
                         max_cpu=float(util[t, :32].max()), max_wired=float(util[t, 32:136].max()),
                         max_wireless=float(util[t, 136:].max()), **lost))

    # Apply the initial weights to precisely GS10's actual observation and draw.
    # These matrices never go back into the engine or into training.
    step = d[-1]["step"]
    prefix = hw, counts[:-1], util[:-1], x[-2]
    prior_mu = initial.d(*prefix, step).detach().numpy()
    old_mean = head.solve(prior_mu).matrix
    prior_y = head.solve(torch.from_numpy(prior_mu).double().add_(draw, alpha=.5).numpy()).matrix
    q = initial.timing(*prefix, y[-1], d[-2]["age"], step, remaining=1)
    post = dict(pre_mean_replicas=int(old_mean.sum()), post_mean_replicas=int(layouts[-1].sum()),
                mean_changed_bits=int((old_mean != layouts[-1]).sum()),
                pre_sampled_replicas=int(prior_y.sum()), post_sampled_replicas=int(y[-1].sum()),
                sampled_changed_bits=int((prior_y != y[-1]).sum()),
                mean_score_change=float((mu[-1]-prior_mu).mean()),
                old_t_same_proposal=q.tolist(), new_t_same_proposal=d[-1]["q"])
    np.savez(out/"offline.npz", mean_layouts=layouts, pre_mean=old_mean, pre_sample=prior_y)
    table(out/"windows.csv", rows)
    table(out/"calendar.csv", _calendar_check(hw, initial, x, mu, util, counts, d))
    table(out/"checked_samples.csv", samples)
    dump(out/"same_input.json", post)
    _plot(out, rows)
