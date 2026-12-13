"""Two isolated event fixtures. No policy search, learner or production arrivals."""
import numpy as np

from .environment_b_design import legal
from .environment_b_pair import ROW, require
from .urban_dst_native import Engine


def _wireless_expiry(lib, hw, weights, x):
    # At one AP with identical simultaneous requests, equal sharing gives each
    # request an upload time strictly greater than 1.5 s. None reaches S.
    service = 6
    upload = hw["input_Mbit"][hw["services"][service][0]] / hw["ap_Mbps"]
    n = int(1.5 / upload) + 1
    batch = np.zeros(n, dtype=ROW)
    batch["id"] = batch["uid"] = np.arange(n)
    batch["service"] = service
    with Engine(lib, n) as e:
        e.install(x, weights, 0, 0)
        e.advance(batch, 1.50001)
        rows, info = e.drain_samples24()
        stats = e.stage_counters()
        require(np.all(e.ends == -1.5) and e.active() == 0
                and e.score(0) == (n, 0, n, 0, 11.5), "Unsettled wireless deadline")
        require(not e.nodes.any() and not e.ticks.any() and not rows
                and not info["pending_stages"] and not any(stats.values()),
                "Wireless expiry created an S action or experience")
        return dict(requests=n, timeouts=n, nominal_upload_s=n*upload,
                    stage_counters=stats, conservation=e.verify())


def _switch(lib, hw, weights, old, new):
    # Request 0 dispatches 10 us before the cut and still occupies a link.
    # Request 1 arrives 5 us before it on a different AP, still uploading.
    cut, service = 7200., 4
    chain = hw["services"][service]
    first = chain[0]
    upload = hw["input_Mbit"][first] / hw["ap_Mbps"]
    batch = np.array([(cut - upload - 1e-5, 0, 0, first-1, service),
                      (cut - 5e-6, 1, 1, first+1, service)], dtype=ROW)
    with Engine(lib, 2) as e:
        e.install(old, weights, 0, 0)
        e.advance(batch, cut)
        resources, _ = e.observe()
        rows, before = e.drain_samples24()
        require(e.active() == 2 and not rows and before["pending_stages"] == 1
                and resources[32:136, 1].sum() == resources[136:, 1].sum() == 1
                and e.nodes[0, 0] == first+1 and not e.nodes[1].any()
                and abs(e.ticks[0, 0, 0] - (cut-1e-5)) < 1e-8, "Invalid cut")
        # Version markers intentionally differ. Both use the same frozen weights.
        e.install(new, weights, 1, 1)
        np.testing.assert_array_equal(e.observe()[0], resources)
        e.advance(batch[:0], cut + 1.50001)
        rows, after = e.drain_samples24()
        stats = e.stage_counters()
        require(e.active() == 0 and (e.ends > cut).all() and not after["pending_stages"]
                and e.ticks[0, 0, 1] > cut and e.ticks[1, 0, 0] > cut
                and stats == dict(observed=2*len(chain), terminal=2, timed_out=0)
                and len(rows) == 2*len(chain), "Missing stage closure across layout change")
        samples = {(s["owner"], s["stage"]): s for s in rows}
        evidence = []
        for owner in (0, 1):
            for j, stage in enumerate(chain):
                s = samples[owner, stage]
                p = int(owner != 0 or j != 0)
                layout = new if p else old
                last = j == len(chain)-1
                end = e.ends[owner] if last else e.ticks[owner, j+1, 0]
                require(s["policy_version"] == s["dispatch_period"] == p
                        and s["action"] + 1 == e.nodes[owner, j] and layout[stage, s["action"]]
                        and s["terminal"] == last and not s["timed_out"]
                        and abs(s["reward"] + end - e.ticks[owner, j, 0]) < 1e-7,
                        "Wrong S action, clock or local reward")
                np.testing.assert_array_equal(s["mask"], layout[stage])
                if not last:
                    nxt = samples[owner, chain[j+1]]
                    np.testing.assert_array_equal(s["next_mask"], nxt["mask"])
                    np.testing.assert_array_equal(s["next_obs"], nxt["obs"])
                evidence.append({k: s[k] for k in ("owner", "stage", "action", "dispatch_period",
                                                   "policy_version", "terminal", "reward")})
        return dict(requests=2, pending_actions_at_cut=before["pending_stages"],
                    fixed_weights=True, samples=evidence, ticks_s=e.ticks.tolist(),
                    end_s=e.ends.tolist(), stage_counters=stats, conservation=e.verify())


def probes(lib, hw, weights):
    """Synthetic masks belong only to these tests, never to an online policy."""
    old = np.eye(28, 32, dtype=bool)
    new = np.roll(old, 1, axis=1)
    require(legal(old, hw) and legal(new, hw), "Illegal fixture masks")
    return dict(wireless_expiry=_wireless_expiry(lib, hw, weights, old),
                cross_window=_switch(lib, hw, weights, old, new))
