"""Synthetic callback records only. No native engine or model needed."""
from hashlib import sha256
import json

import numpy as np
import pytest

from edge_joint.native7200.validation.city_value import tape
from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.urban_dst_ledger import H, Ledger
from edge_joint.native7200.validation.urban_dst_review import review_run
from edge_joint.native7200.validation.urban_profile import city_profile


class _One:
    def __init__(self, spec, key):
        pass

    def requests(self, step):
        offset = H-.2 if step == 23*12 else .5
        return np.array([(step*H+offset, -1, 24, 8)],
                        dtype=[("seconds", "<f8"), ("uid", "<i8"), ("ap", "u1"), ("service", "u1")])


@pytest.fixture
def example(tmp_path):
    city = city_profile()
    batch, _, _, _ = tape(city, 23, 20272101, 10, tmp_path, demand=_One)
    ends = -(batch["t"] + 1.5)
    nodes = np.zeros((11, 3), dtype=np.uint8)
    ticks = np.zeros((11, 3, 2))
    # Service 8, stage 24 on host 24 right at the boundary. It completes after
    # the replica is withdrawn. The next stage starts under the new layout.
    ticks[0, :2] = [[H, H], [H+.6, H+.78]]
    nodes[0, :2] = [25, 26]
    ends[0], ends[-1] = H+1.1, 0.
    for key, data in (("ends", ends), ("nodes", nodes), ("ticks", ticks)):
        np.save(tmp_path / (key + ".npy"), data, allow_pickle=False)

    plan = np.stack([np.eye(28, 32, dtype=bool)] * 10)
    plan[1:, 24, 24] = False
    plan[1:, 24, 31] = True
    proposals = plan.copy()
    book = Ledger()
    decisions, payments = [], []
    rng = np.random.default_rng(20272105)
    for t, layout in enumerate(plan):
        q = [0., 1.] if t else None
        cmd = ("REDEPLOY" if rng.random() < .9 else "KEEP") if t else "INITIAL"
        if cmd == "KEEP":
            proposals[t] = plan[0]
        h, c = fees(layout, plan[max(0, t-1)], city["hardware"])
        decisions.append(dict(t=t, age=max(t, 1), command=cmd, q=q, holding=h, switch=c,
                              p_redeploy=.9 if t else None, d_version=int(t == 9),
                              t_version=int(t == 9), s_version=t))
        stop = 11 if t == 9 else t+1
        payments.append(book.pay(t, batch["t"][:stop], ends[:stop] if t else [0.], h, c, t == 9))
    np.savez(tmp_path / "matrices.npz", candidate=proposals, installed=plan)
    for key, data in (("decisions", decisions), ("payments", payments), ("cohorts", book.cohorts())):
        (tmp_path / (key + ".json")).write_text(json.dumps(data), encoding="utf8")
    return tmp_path


def test_review_read_only_and_dispatch_at_exact_boundary(example):
    def files():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in example.iterdir()}
    source = files()
    result = review_run(example)
    assert files() == source
    assert result["changes"] == result["through_withdrawal"] == result["carried"] == 1
    assert result["keep"] + result["redeploy"] == 9
    assert result["dispatches"] == 2 and result["no_dispatch_timeouts"] == 9
    assert result["tail_pending"] == 1 and result["pending_target"] == 0
    assert result["arrived"] == 10 and result["completed"] == 1
    assert result["penalized_ms"] == pytest.approx((1300+9*11500)/10)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name,t,key,value", [
    ("decisions", 1, "command", "KEEP"),
    ("decisions", 1, "age", 2),
    ("decisions", 2, "switch", .2),
    ("decisions", 2, "p_redeploy", .1),
    ("decisions", 9, "d_version", 0),
    ("decisions", 9, "s_version", 8),
    ("payments", 1, "carried", 0),
    ("cohorts", 0, "p99_completed_ms", 1.),
])
def test_reject_rewritten_ledgers(example, name, t, key, value):
    path = example / (name + ".json")
    rows = json.loads(path.read_text())
    rows[t][key] = value
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        review_run(example)


def test_reject_old_mask_for_new_dispatch(example):
    path = example / "ticks.npy"
    ticks = np.load(path, allow_pickle=False)
    ticks[0, 0] += .01
    np.save(path, ticks)
    with pytest.raises(ValueError, match="Ineligible dispatch"):
        review_run(example)
