"""No native calls, training or physical rollouts. Inputs are synthetic arrays."""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch

if importlib.util.find_spec("training.interrupt192"):
    from training import interrupt192 as m
else:
    from training import interrupt192_draft as m


def test_keys_are_paired_only_for_the_conditioned_intervention():
    words = set()
    for i, (t, _) in m.CASES.items():
        for rep in range(m.TRIALS):
            a = m.seed(i, t, "suffix", rep)
            b = m.seed(i, t, "whole", rep)
            assert a == m.seed(i, t, "row", rep)
            words.update((a, b))
            assert m.seed(i, t+1, rep=rep) == m.key("dev", i, ("actor", m.key("dev", i, "eval"), 0, t+1))
    assert len(words) == 4*m.TRIALS


def test_conditional_race_does_not_weight_by_illegal_cells_or_stop():
    n = 3
    k = m.STAGE*n
    logits = np.zeros(m.M*n+1)
    mask = np.ones(len(logits), bool)
    mask[k+1] = False
    logits[-1] = 4000.
    logits[k:k+3] = [-3000., 9999., -3000.+np.log(4.)]
    rng = np.random.default_rng(111)
    for _ in range(32):
        noise = m.actor.race(rng, len(logits))
        assert m.pick(logits, mask, noise, n) == len(logits)-1
        j = m.pick(logits, mask, noise, n, m.STAGE)
        assert j == (k+2 if np.log(4.)+noise[k+2] > noise[k] else k)
    mask[k:k+3] = False
    with pytest.raises(ValueError, match="no legal site"):
        m.pick(logits, mask, noise, n, m.STAGE)


def test_conditional_logp_even_for_underflowing_mass():
    n = 2
    k = m.STAGE*n
    mask = np.ones((3, m.M*n+1), dtype=bool)
    logits = np.zeros(mask.shape[1])
    logits[k:k+2] = [-1900., -1900.+np.log(2.)]
    lp = logits-np.logaddexp.reduce(logits)
    ids = np.array([1, k+1, len(logits)-1])
    tr = SimpleNamespace(x=np.zeros((m.M, n)), ids=ids, logp=lp[ids], mask=mask, z=None,
                         dynamic=np.zeros((*mask.shape, 11)))
    net = lambda _: (torch.tensor(logits), torch.tensor(tr.dynamic[0]))
    saved = tr.logp.copy()
    p, stats = m.probe(tr, net, 1, True)
    assert np.exp(stats["row_logmass"]) == 0.
    np.testing.assert_allclose(p, [0., np.log(2./3), saved[2]], atol=1.e-12)
    np.testing.assert_allclose(np.exp(stats["conditional_site_logp"]), [1/3, 2/3])
    q, _ = m.probe(tr, net, 1, False)
    np.testing.assert_array_equal(q, np.r_[0., saved[1:]])
    np.testing.assert_array_equal(tr.logp, saved)
    with pytest.raises(ValueError, match="bad prefix"):
        m.probe(tr, net, 2, True)
    with pytest.raises(ValueError, match="outside row"):
        m.probe(tr, net, 0, True)


def test_intervene_prefix_and_suffix_use_live_masks_without_native_code(monkeypatch):
    n = 2
    D = m.M*n
    target = m.STAGE*n
    s = SimpleNamespace(n=n, edges=0, route=None, dst=None, entry=None, work=None, mb=None)
    w = SimpleNamespace(s=s, t=8, caps=np.zeros((9, n)), pins=None)
    resp = SimpleNamespace(extend=True, scale=False, unit=False, table=None)
    calls = []
    class Prefix:
        def __init__(self, *_):
            self.ids = []
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def choices(self, prev):
            if prev >= 0:
                self.ids.append(prev)
            mask = np.zeros(D+1, dtype=bool)
            if not self.ids:
                mask[[0, 1]] = True
            elif len(self.ids) == 1:
                mask[[2, target+1]] = True
            elif len(self.ids) == 2:
                mask[target+1 if self.ids[-1] == 2 else 2] = True
            else:
                mask[-1] = True
            return mask
    def stub_next(h, prev, mask, raw, load):
        load[:] = [1., 2.]
        return 0
    api = SimpleNamespace(e192_flow=lambda *args:1, e192_next=stub_next,
                          e192_finish=lambda h:calls.append(h))
    def stub_sample(*args, fixed):
        return SimpleNamespace(ids=np.array(fixed), load=np.array([1., 2.]))
    monkeypatch.setattr(m.actor, "Prefix", Prefix)
    monkeypatch.setattr(m.actor, "_flow", lambda:api)
    monkeypatch.setattr(m.actor, "features", lambda *_:None)
    monkeypatch.setattr(m.actor, "ptr", lambda x:x)
    monkeypatch.setattr(m.actor, "sample", stub_sample)
    b = torch.zeros(D+1, dtype=torch.float64)
    b[0] = b[2] = 10000.
    net = lambda _: (b, torch.zeros(D+1, 11, dtype=torch.float64))
    def trial(condition, first=1):
        return m.intervene(w, net, resp, np.zeros((32, 8)), np.random.default_rng(3),
                           np.array([first]), condition)
    np.testing.assert_array_equal(trial(False).ids, [1, 2, target+1, D])
    np.testing.assert_array_equal(trial(True).ids, [1, target+1, 2, D])
    with pytest.raises(ValueError, match="illegal"):
        trial(False, 7)
    assert calls == [1, 1, 1]


def test_account_keeps_old_inflight_and_uses_the_pre_drain_backlog():
    f = np.zeros((m.LENGTH*m.STEP, 24))
    f[:, 0] = 12000.
    f[0, 4], f[-1, 4] = 10000., 10001.
    f[:-1, 23] = f[:-1, 4]
    f[:, 1] = f[:, 0] - np.diff(np.r_[3., f[:, 23]])
    f[:, 3] = 4.
    f[-1, 3] += 120.
    f[-1, 19] = 7.
    e = f[:, 3].reshape(-1, m.STEP).sum(1)[:, None]
    charge = f[:, 3].sum()
    row = m.account(123., f, e, charge+123., 3)
    assert row["post_area"] == charge
    assert row["post_area_per_new"] == charge/f[:, 0].sum()
    assert row["severe"] and not row["step_severe"] and row["over_frames"] == 1
    assert row["drain_s"] == 7.
    with pytest.raises(ValueError, match="inventory"):
        m.account(123., f, e, charge+123., 0)
    with pytest.raises(AssertionError):
        m.account(123., f, e, charge, 3)
    with pytest.raises(AssertionError):
        m.account(123., f, e[::-1], charge+123., 3)


def test_contrast_counts_every_trial_and_compares_matched_seeds():
    def row(mode, rep, area, bad):
        return dict(mode=mode, rep=rep, choice=int(mode == "row"), new=10, prior_live=1, seed=rep, post_area=area,
                    stream=dict(total=area+125., requests=20, hash=7),
                    costs=[area], severe=bad, step_severe=bad, copies=1)
    rows = [row("reference", 0, 100., True)]
    for rep in range(m.TRIALS):
        rows.extend([row("suffix", rep, 40., True), row("row", rep, 30.+rep, False),
                     row("whole", rep, 50., False)])
    report = m.contrast(rows)
    assert report["row"]["rescued"] == m.TRIALS
    assert report["row_minus_suffix"]["wins"] == 10
    assert report["row_minus_suffix"]["losses"] == 1
    assert report["row_minus_suffix"]["severe_delta"] == -m.TRIALS
    assert report["row_minus_suffix"]["delta_per_new"] == pytest.approx(-.45)
    rows[2]["seed"] = 98
    with pytest.raises(ValueError, match="pairing"):
        m.contrast(rows)
    rows[-1]["stream"]["hash"] = 8
    with pytest.raises(ValueError, match="population"):
        m.contrast(rows)


def test_compare_warning_float_tolerance_does_not_blur_prefix_identity():
    a = dict(prefix=111, before=dict(F=3., sites_upper=[3, 6]), selected=None)
    m.compare_warning(a, a)
    m.compare_warning({**a, "before":dict(F=3.+1.e-14, sites_upper=[3, 6])}, a)
    with pytest.raises(AssertionError):
        m.compare_warning({**a, "prefix":112}, a)
