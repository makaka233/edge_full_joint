"""EXP123 future D interface only: globally select a legal binary layout.

Not called by J0/J1. Scores control coverage and redundancy in one optimization;
no illegal binary draft, repair, copy quota, CPU mask, or candidate pool.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, linprog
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


def cpu_load_certificate(matrix, work_rate, cpu_capacity, committed_work=None, window=24.):
    """EXP125 ideal-flow load lower bound; never an actual scheduling guarantee.

    Rates are already revealed/estimated at the decision. Existing committed
    work stays on its actual node and is amortized over the declared window.
    With committed_work=None this is the historical edge_d.world LP exactly.
    """
    x=np.asarray(matrix,dtype=bool);work=np.asarray(work_rate,dtype=float)
    cpu=np.asarray(cpu_capacity,dtype=float)
    if x.shape!=(len(work),len(cpu)) or not x.any(1).all():raise ValueError('Uncovered CPU LP layout')
    committed=np.zeros_like(cpu) if committed_work is None else np.asarray(committed_work,dtype=float)
    if np.any(work<0) or np.any(cpu<=0) or np.any(committed<0) or window<=0:raise ValueError('Invalid CPU LP units')
    if not all(np.isfinite(a).all() for a in (work,cpu,committed)):raise ValueError('Nonfinite CPU input')
    ij=np.argwhere(x);count=len(ij);eq=np.zeros((len(work),count+1));ub=np.zeros((len(cpu),count+1))
    eq[ij[:,0],np.arange(count)]=1.;ub[ij[:,1],np.arange(count)]=1.;ub[:,-1]=-cpu
    fit=linprog(np.r_[np.zeros(count),1.],A_eq=eq,b_eq=work,A_ub=ub,
                b_ub=-committed/window,bounds=(0,None),method='highs')
    if not fit.success:raise RuntimeError('CPU load certificate failed: '+fit.message)
    flow=np.zeros(x.shape);flow[ij[:,0],ij[:,1]]=fit.x[:-1]
    load=flow.sum(0)+committed/window
    return dict(rho=float(fit.x[-1]),flow=flow,node_load=load,
                capacity_deficit=np.maximum(load-cpu,0.),work_rate=work.copy(),
                committed_rate=committed/window,window=float(window))


@dataclass(frozen=True)
class FoundationLayout:
    matrix: np.ndarray
    objective: float
    resource_used: np.ndarray
    solver_status: int
    mip_gap: float
    expected_flow: np.ndarray
    overload: np.ndarray
    cpu_rho: float
    solve_seconds: float
    cpu_weight: float


def decode_foundation_scores(relative_scores, marginal, curvature, stage_resources, node_capacity,
                             work_rate, cpu_capacity, *, committed_work=None, window=24.,
                             cpu_weight=1., time_limit=30.):
    """EXP125 one legal solve with concave copy utility and *soft* CPU overload.

    max A.X + sum_k[m_k c_k - a_k c_k(c_k-1)/2] - beta sum_n z_n
    y_kn <= work_k X_kn; sum_n y_kn=work_k;
    sum_k y_kn/F_n + committed_n/(window F_n) <= 1+z_n, z_n>=0.
    X has exactly the original coverage/RAM/SSD constraints. All original legal
    X extend to feasible y,z (overload is unbounded). No CPU mask, copy budget,
    illegal proposal repair or fallback. The continuous rank variables linearize
    concave count utility; their strictly decreasing coefficients imply a prefix
    optimum, since their sum is the integer c_k. Solver failures are explicit.
    """
    import time
    from scipy.sparse import lil_matrix
    started=time.perf_counter();a=np.asarray(relative_scores,dtype=float)
    spec=np.asarray(stage_resources,dtype=float);cap=np.asarray(node_capacity,dtype=float)
    m=np.asarray(marginal,dtype=float);curve=np.asarray(curvature,dtype=float)
    work=np.asarray(work_rate,dtype=float);cpu=np.asarray(cpu_capacity,dtype=float)
    if a.ndim!=2:raise ValueError('Expected stage-node relative scores')
    k,n=a.shape;count=k*n
    committed=np.zeros(n) if committed_work is None else np.asarray(committed_work,dtype=float)
    if spec.shape!=(k,2) or cap.shape!=(n,2) or m.shape!=(k,) or curve.shape!=(k,) or work.shape!=(k,) or cpu.shape!=(n,) or committed.shape!=(n,):raise ValueError('Mismatched foundation shapes')
    if not all(np.isfinite(v).all() for v in (a,spec,cap,m,curve,work,cpu,committed)):raise ValueError('Nonfinite foundation input')
    if np.any(curve<=0) or np.any(work<0) or np.any(cpu<=0) or np.any(committed<0) or np.any(spec<0) or np.any(cap<=0) or cpu_weight<0 or window<=0 or time_limit<=0:raise ValueError('Invalid foundation scales')
    # Centering is part of the public parameterization: common pair-head offsets
    # have identically zero effect. Redundancy has its own stage-specific action.
    a=a-a.mean(1,keepdims=True)
    # x (binary), fraction of new offered stage work y (continuous), count ranks
    # u (continuous), normalized node overload z (continuous).
    xi=np.arange(count).reshape(k,n);yi=count+xi;ui=2*count+xi;zi=3*count+np.arange(n)
    size=3*count+n;rows=3*k+3*n+count
    mat=lil_matrix((rows,size),dtype=float);lower=np.full(rows,-np.inf);upper=np.full(rows,np.inf);r=0
    for stage in range(k):mat[r,xi[stage]]=1;lower[r]=1;r+=1
    for resource in range(2):
        for node in range(n):mat[r,xi[:,node]]=spec[:,resource];upper[r]=cap[node,resource];r+=1
    for stage in range(k):mat[r,yi[stage]]=1;lower[r]=upper[r]=float(work[stage]>0);r+=1
    for stage in range(k):
        for node in range(n):mat[r,yi[stage,node]]=1;mat[r,xi[stage,node]]=-1;upper[r]=0;r+=1
    for stage in range(k):mat[r,xi[stage]]=1;mat[r,ui[stage]]=-1;lower[r]=upper[r]=0;r+=1
    for node in range(n):
        mat[r,yi[:,node]]=work/cpu[node];mat[r,zi[node]]=-1
        upper[r]=1-committed[node]/(window*cpu[node]);r+=1
    assert r==rows
    objective=np.r_[-a.ravel(),np.zeros(count),-(m[:,None]-curve[:,None]*np.arange(n)).ravel(),np.full(n,float(cpu_weight))]
    bounds=Bounds(np.zeros(size),np.r_[np.ones(3*count),np.full(n,np.inf)])
    result=milp(objective,integrality=np.r_[np.ones(count),np.zeros(2*count+n)],bounds=bounds,
                constraints=LinearConstraint(mat.tocsc(),lower,upper),
                options={'time_limit':float(time_limit),'mip_rel_gap':0.})
    if not result.success or result.x is None:raise RuntimeError(f'Foundation MILP failed: {result.status}: {result.message}')
    matrix=result.x[:count].reshape(k,n)>.5;used=matrix.T@spec
    if not matrix.any(1).all() or np.any(used>cap+1e-7) or np.max(np.abs(result.x[:count]-matrix.ravel()))>1e-6:raise AssertionError('Foundation solver violated original legality')
    flow=result.x[count:2*count].reshape(k,n)*work[:,None]
    certificate=cpu_load_certificate(matrix,work,cpu,committed,window)
    return FoundationLayout(matrix,float(-result.fun),used,int(result.status),float(result.mip_gap),
                flow,result.x[3*count:].copy(),certificate['rho'],time.perf_counter()-started,float(cpu_weight))
