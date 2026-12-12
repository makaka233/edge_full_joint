"""Cross-check mathematics without physical windows or training checkpoints."""
import numpy as np
import pytest

from edge_joint.native7200.validation import parameter_study as p
from scripts.native_7200s import command_for


def controls():
    data = p.history._verified(p.history.SOURCE/"preflight.json",p.PREFLIGHT)
    return {k:np.unpackbits(np.frombuffer(bytes.fromhex(x["matrix"]),dtype="u1"))
            .reshape(28,32).astype(bool) for k,x in data.items()}


def test_recompute_choices_with_cross_check():
    hw=p.profile()["hardware"]
    for name in ("whole4","whole5"):
        a,b=p.enumerate_idle(hw,p.routes(hw)[2],controls()[name])
        assert a.shape == (32,10) and (b<=a+p.TOL_MS).all()
        # Prior exploratory result. Recompute by path search and dynamic programming.
        expected={(ap,6) for ap in range(24,32)}
        if name=="whole5":
            expected.add((25,3))
        assert set(zip(*np.where((a-b)>p.TOL_MS)))==expected
        assert (a-b).mean()==pytest.approx(.08883498787878785 if name=="whole5" else .08585726060606064)


def test_actions_match_explicit_placement_checks():
    hw=p.profile()["hardware"]
    x=controls()["whole5"]
    rows,pairs=p.alternatives(x,hw)
    assert len(rows)==140 and len(pairs)==len(set(pairs))
    for row in rows:
        k,i=row["stage"],row["src"]
        n=0
        for j in np.flatnonzero(~x[k]):
            y=x.copy()
            y[k,i]=False
            y[k,j]=True
            n+=int(p.legal(y,hw))
        assert n==row["moves"]
    for k,i,l,j in pairs:
        y=x.copy()
        y[k,[i,j]]=y[k,[j,i]]
        y[l,[i,j]]=y[l,[j,i]]
        assert (x!=y).sum()==4 and p.legal(y,hw) and np.array_equal(x.sum(1),y.sum(1))


def test_only_tested_stage_is_held_out_and_device_direction_does_not_matter():
    err,rev=p.scaled_error([[1,2],[2,4],[4,2]])
    assert rev.tolist()==[True]
    np.testing.assert_allclose(err[:,0],[1,1,3])
    flip,_=p.scaled_error([[2,1],[4,2],[2,4]])
    np.testing.assert_allclose(err,flip)
    exact,rank=p.scaled_error([[1,2,3],[2,4,6]])
    assert exact.max()<1e-12 and not rank.any()
    for invalid in ([[1.,0],[1,2]],[[1,2]],[[1,np.nan],[2,3]]):
        with pytest.raises(ValueError):
            p.scaled_error(invalid)


def test_immutable_output_and_no_simulator_command(tmp_path):
    with pytest.raises(ValueError):
        p.run(tmp_path/"output")
    args,_,path=command_for("audit-parameters",["--portable","--output",f"runs/results/{p.ROUND}/scratch"])
    assert path.name=="scratch" and "edge_joint.native7200.validation.parameter_study" in args
    with pytest.raises(ValueError):
        command_for("audit-parameters",["--output","outside"])


def test_no_readout_of_modified_or_partial_evidence(tmp_path):
    from edge_joint.native7200.validation.parameter_readout import summarize
    src = tmp_path/"audit"
    src.mkdir()
    dest = tmp_path/"review"
    record=src/"receipt.json"
    record.write_text('{"portable":true}')
    with pytest.raises(ValueError, match="full Windows"):
        summarize(src,dest,"test")
    record.write_text('{"portable":false,"sha256":{"x.csv":"wrong"}}')
    (src/"x.csv").write_text("altered")
    with pytest.raises(ValueError, match="Changed audit"):
        summarize(src,dest,"test")
    assert not dest.exists()
