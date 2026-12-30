"""Independent tests of the offline four-arm secondary analysis."""
import numpy as np
import pytest

from research.REBUILD192 import quartet_variance as q


def test_rebuild_future_cost_and_prefix_scores():
    s=np.zeros((4,12,2))
    a=np.zeros((4,12))
    s[0,0]=[1.,0.]
    s[1,5]=[0.,2.]
    a[0,-1]=11.
    a[1,2]=3.
    pairs=q.fv.pairing(s,a)
    result,err=q.rebuild(s,a,pairs,2)
    np.testing.assert_array_equal(result[0,0],[4.,-11.])
    assert not any(err.values())
    pairs[1,1,0]+=1.
    with pytest.raises(AssertionError):
        q.rebuild(s,a,pairs,2)
    with pytest.raises(ValueError):
        q.rebuild(s.astype(np.float32),a,pairs,2)


def test_unitization_exact_zero_tiny_and_bias_reversal():
    a=np.array([[0.,0.],[3.,4.],[1.e-12,0.]])
    d=q.normalize(a)
    np.testing.assert_array_equal(d[0],[0.,0.])
    np.testing.assert_allclose(d[1],a[1]/(5+1.e-12),rtol=0,atol=1.e-16)
    np.testing.assert_allclose(d[2],[.5,0.])
    # Conditionally iid fair signs s; costs 7+c*s. Opposite signs give h=2*c.
    # X uniform over three systems with c=5,-1,-1. The two means have opposite signs.
    h=[]
    for c in (5.,-1.,-1.):
        for l in (-1.,1.):
            for r in (-1.,1.):
                h.append(.5*((7+c*l)-(7+c*r))*(l-r))
    h=np.array(h)[:,None]
    assert h.mean()==1. and q.normalize(h).mean()<0.


def test_delete_incident_pairs_restore_three_mean_and_direction():
    h=np.array([[[3.,0.],[0.,1.]]]*3)
    raw=q.influence(h,0)
    d=q.influence(q.normalize(h),0)
    assert raw["pairs"]==[[0,1],[0,2],[0,3]]
    assert raw["arithmetic_weight"]==.5
    assert raw["incident_fixed_norm"]==1.5 and raw["without_norm"]==1.
    assert raw["incident_projection"]==pytest.approx(.9)
    assert raw["cosine"]==pytest.approx(1/np.sqrt(10))
    assert d["cosine"]==pytest.approx(1/np.sqrt(2))
    assert d["relative_delta"]==pytest.approx(1.)
    assert sum(q.influence(h,k)["incident_projection"] for k in range(4))==pytest.approx(2.)
    assert q.influence(np.zeros_like(h),0)["cosine"] is None
    assert q.influence(np.zeros_like(h),1)["relative_delta"] is None


def test_individual_arm_weight_is_not_vector_projection():
    h=np.array([[[-1.],[2.]]]*3)
    assert q.influence(h,0)["incident_projection"]==-1.
    assert q.influence(h,0)["arithmetic_weight"]==.5


def test_mixed_dot_distinct_slots_and_duplicate_observations():
    u=np.array([[3.,-1.],[1.,4.],[1.,0.]])
    v=np.array([[1.,1.],[-8.,2.],[0.,9.]])
    c=np.array([[1,1,1],[2,0,1],[0,3,0]])
    result=q.mixed_dot(u,v,c)
    for out,counts in zip(result,c):
        ids=np.repeat(np.arange(3),counts)
        ref=np.mean([u[i]@v[j] for a,i in enumerate(ids) for b,j in enumerate(ids) if a!=b])
        assert out==pytest.approx(ref)
    assert result[-1]==pytest.approx(u[1]@v[1])


def test_secondary_cluster_intervals_and_delete():
    h=np.random.default_rng(943).normal(size=(5,3,2,4))
    d=q.normalize(h)
    seed,draws=495,53
    raw=q.fv.report(h,seed=seed,draws=draws)
    direction=q.fv.report(d,seed=seed,draws=draws)
    extra=q.supplementary(h,d,raw,direction,seed=seed,draws=draws)
    u,v=h.mean((1,2)),d.mean((1,2))
    def mixed(ids):
        return np.mean([u[i]@v[j] for a,i in enumerate(ids) for b,j in enumerate(ids) if a!=b])
    sample=[mixed(ids) for ids in np.random.default_rng(seed).integers(5,size=(draws,5))]
    expected=[mixed(np.delete(np.arange(5),i)) for i in range(5)]
    np.testing.assert_allclose(extra["h_cross_d"]["deleted_values"],expected)
    np.testing.assert_allclose(extra["h_cross_d"]["ci95"],np.quantile(sample,[.025,.975]))
    np.testing.assert_allclose(extra["direction_fraction"]["mean"],
                               1-direction["variance_1x4"]/direction["variance_2x2"])


def test_severity_has_strict_thresholds_and_never_drops_arms():
    h=np.ones((1,3,2,3))
    arms=[dict(index=q.SYSTEMS[0],requests=5,total=5.,delay=1.,backlog=10000+(arm==1),
               elapsed_physical=87300.+(arm==3)) for arm in range(4)]
    data,affected=q.effects(h,q.normalize(h),[arms])
    assert len(data)==4
    assert [r["arm"]["arm"] for r in affected]==[1,3]


def test_wrong_digest_or_reused_output_rejected(monkeypatch):
    monkeypatch.setattr(q.Path,"read_bytes",lambda self:b"changed")
    with pytest.raises(ValueError,match="sha"):
        q.read(q.ROOT/"bad",{},"0"*64)
    monkeypatch.setattr(q.Path,"exists",lambda self:True)
    with pytest.raises(ValueError,match="fresh"):
        q.destination("quartet_variance_a")
