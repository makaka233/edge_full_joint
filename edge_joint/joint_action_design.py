"""EXP123 future D interface only: globally select a legal binary layout.

Not called by J0/J1. Scores control coverage and redundancy in one optimization;
no illegal binary draft, repair, copy quota, CPU mask, or candidate pool.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class ScoredLayout:
    matrix: np.ndarray
    objective: float
    resource_used: np.ndarray
    solver_status: int
    mip_gap: float


def decode_scores(scores, stage_resources, node_capacity, *, time_limit=30.):
    """Maximize sum(scores * X) over the original RAM/SSD + coverage set.

    Scores are unrestricted finite learned preferences, not a binary proposal.
    One globally feasible solve decides both the compulsory coverage and optional
    copies. The caller must handle an explicit failure; there is no repair path.
    No physical engine is instantiated or advanced.
    """
    scores=np.asarray(scores,dtype=np.float64)
    spec=np.asarray(stage_resources,dtype=np.float64)
    capacity=np.asarray(node_capacity,dtype=np.float64)
    if scores.ndim!=2 or not all(scores.shape):
        raise ValueError('Expected a nonempty stage-by-node score matrix')
    stages,nodes=scores.shape
    if spec.shape!=(stages,2) or capacity.shape!=(nodes,2):
        raise ValueError('Expected original RAM/SSD columns with matching stage/node counts')
    if not all(np.isfinite(x).all() for x in (scores,spec,capacity)):
        raise ValueError('Scores and resource tables must be finite')
    if np.any(spec<0) or np.any(capacity<=0) or not np.isfinite(time_limit) or time_limit<=0:
        raise ValueError('Resource requirements must be nonnegative; capacity/time limit positive')
    count=stages*nodes
    variables=np.arange(count).reshape(stages,nodes)
    rows=np.concatenate((np.repeat(np.arange(stages),nodes),
                         np.tile(stages+np.arange(nodes),stages),
                         np.tile(stages+nodes+np.arange(nodes),stages)))
    columns=np.tile(variables.ravel(),3)
    values=np.concatenate((np.ones(count),np.repeat(spec[:,0],nodes),np.repeat(spec[:,1],nodes)))
    constraints=LinearConstraint(coo_matrix((values,(rows,columns)),shape=(stages+2*nodes,count)).tocsc(),
        np.r_[np.ones(stages),np.full(2*nodes,-np.inf)],
        np.r_[np.full(stages,np.inf),capacity[:,0],capacity[:,1]])
    result=milp(-scores.ravel(),integrality=np.ones(count),bounds=Bounds(0.,1.),
                constraints=constraints,options={'time_limit':float(time_limit),'mip_rel_gap':0.})
    if not result.success or result.x is None:
        raise RuntimeError(f'Global legal score optimization failed: {result.status}: {result.message}')
    # Numerical interpretation of the solver's integral variables, not policy thresholding.
    matrix=result.x.reshape(stages,nodes)>.5
    used=matrix.T@spec
    if not matrix.any(1).all() or np.any(used>capacity+1e-7):
        raise AssertionError('Solver output violates original coverage/RAM/SSD constraints')
    if np.max(np.abs(result.x-np.rint(result.x)))>1e-6:
        raise AssertionError('Solver returned a nonintegral layout')
    return ScoredLayout(matrix,float(np.sum(scores*matrix)),used,int(result.status),float(result.mip_gap))
