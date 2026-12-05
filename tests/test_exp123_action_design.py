"""Zero-GS tests of a future action interface; never used as training evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from edge_joint.joint_action_design import decode_scores


def test_scores_control_basic_coverage_and_redundancy():
    spec=np.ones((2,2));capacity=np.full((2,2),4.)
    first=decode_scores([[-1,-2],[-2,-1]],spec,capacity)
    second=decode_scores([[-2,-1],[-1,-2]],spec,capacity)
    assert first.matrix.tolist()==[[True,False],[False,True]]
    assert second.matrix.tolist()==[[False,True],[True,False]]
    assert first.matrix.sum()==second.matrix.sum()==2
    all_positive=decode_scores(np.ones((2,2)),spec,capacity)
    assert all_positive.matrix.sum()==4


def test_resource_competition_requires_global_assignment():
    # Independent per-stage favorite is infeasible. The global optimum must send
    # stage 0 to node 1 so stage 1 can take its much more valuable node 0.
    result=decode_scores([[4,3],[100,0]],np.ones((2,2)),np.ones((2,2)))
    assert result.matrix.tolist()==[[False,True],[True,False]]
    assert result.objective==103


def test_infeasibility_is_not_hidden_by_repair():
    with pytest.raises(RuntimeError,match='optimization failed'):
        decode_scores(np.zeros((2,1)),np.full((2,2),2.),np.ones((1,2)))
    with pytest.raises(ValueError,match='finite'):
        decode_scores([[np.nan]],[[1,1]],[[2,2]])


def test_actual_exp114_dimensions_and_constraints_without_physics():
    table=json.loads((Path(__file__).resolve().parents[1]/'runs/results/EXP114/resource_tables.json').read_text(encoding='utf8'))
    spec=np.asarray([[s['ram'],s['ssd']] for s in table['stages']])
    capacity=np.asarray([[n['available_ram'],n['available_ssd']] for n in table['nodes']])
    assert spec.shape==(28,2) and capacity.shape==(32,2)
    scores=np.full((28,32),-10.)
    scores[np.arange(28),np.arange(28)]=1.
    result=decode_scores(scores,spec,capacity)
    assert result.matrix.shape==(28,32) and result.matrix.sum()==28
    assert result.matrix[np.arange(28),np.arange(28)].all()
    assert (result.resource_used<=capacity+1e-7).all()
    alternate=np.roll(scores,1,axis=1)
    changed=decode_scores(alternate,spec,capacity)
    assert changed.matrix[np.arange(28),(np.arange(28)+1)%32].all()
    assert np.count_nonzero(changed.matrix!=result.matrix)==56


def test_representative_coordinates_affect_global_selection():
    # Symmetric resource-rich feasible set isolates the action interface itself.
    # All 896 preferences participate in the objective; no decoder-specific field
    # can erase them. One negative background keeps coverage minimal.
    spec=np.ones((28,2));capacity=np.full((32,2),100.)
    for stage,node in ((0,0),(0,31),(13,17),(27,0),(27,31)):
        scores=np.full((28,32),-1.)
        scores[stage,node]=10.
        layout=decode_scores(scores,spec,capacity)
        assert layout.matrix[stage,node]
        assert layout.matrix.sum()==28
