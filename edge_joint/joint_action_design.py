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


@dataclass(frozen=True)
class CapacityLayout(FoundationLayout):
    """EXP125R1: physical units and the *modelled* stress proxy are explicit."""
    position_utility: float
    count_utility: np.ndarray
    cpu_proxy_cost: float
    reference_burst: np.ndarray
    workload_area: np.ndarray
    proxy_seconds: float
    solver_flow_load: np.ndarray


def _capacity_program(a, marginal, curvature, spec, cap, work, cpu, committed, extras):
    """Shared original legal set. No CPU feasibility restriction is added here."""
    from scipy.sparse import lil_matrix
    a=np.asarray(a,float);spec=np.asarray(spec,float);cap=np.asarray(cap,float)
    m=np.asarray(marginal,float);curve=np.asarray(curvature,float)
    work=np.asarray(work,float);cpu=np.asarray(cpu,float);committed=np.asarray(committed,float)
    if a.ndim!=2:raise ValueError('Expected stage-node scores')
    k,n=a.shape;p=k*n
    if spec.shape!=(k,2) or cap.shape!=(n,2) or m.shape!=(k,) or curve.shape!=(k,) or work.shape!=(k,) or cpu.shape!=(n,) or committed.shape!=(n,):raise ValueError('Capacity input shape mismatch')
    if not all(np.isfinite(v).all() for v in (a,spec,cap,m,curve,work,cpu,committed)):raise ValueError('Nonfinite capacity inputs')
    if np.any(curve<=0) or np.any(work<0) or np.any(cpu<=0) or np.any(committed<0) or np.any(spec<0) or np.any(cap<=0):raise ValueError('Invalid capacity input units')
    a=a-a.mean(1,keepdims=True)
    xi=np.arange(p).reshape(k,n);yi=p+xi;ui=2*p+xi
    rows=3*k+2*n+p;size=3*p+extras
    mat=lil_matrix((rows,size));lo=np.full(rows,-np.inf);hi=np.full(rows,np.inf);r=0
    for j in range(k):mat[r,xi[j]]=1;lo[r]=1;r+=1
    for resource in range(2):
        for node in range(n):mat[r,xi[:,node]]=spec[:,resource];hi[r]=cap[node,resource];r+=1
    for j in range(k):mat[r,yi[j]]=1;lo[r]=hi[r]=float(work[j]>0);r+=1
    for j in range(k):
        for node in range(n):mat[r,yi[j,node]]=1;mat[r,xi[j,node]]=-1;hi[r]=0;r+=1
    for j in range(k):mat[r,xi[j]]=1;mat[r,ui[j]]=-1;lo[r]=hi[r]=0;r+=1
    assert r==rows
    obj=np.r_[-a.ravel(),np.zeros(p),-(m[:,None]-curve[:,None]*np.arange(n)).ravel(),np.zeros(extras)]
    bounds=Bounds(np.zeros(size),np.r_[np.ones(3*p),np.full(extras,np.inf)])
    integral=np.r_[np.ones(p),np.zeros(2*p+extras)]
    return a,spec,cap,work,cpu,committed,xi,yi,mat,lo,hi,obj,bounds,integral


def workload_area_proxy(flow, work_rate, cpu_capacity, committed_work, stage_job_work,
                        *, window=24., quadrature_points=24):
    """Finite stress-scenario workload area (CU seconds), NOT an E2E predictor.

    A compound-Poisson reference with CU arrival rate F has work variance rate
    F E[W^2]/E[W]. Its one-standard-deviation, H-second burst is used as a fixed
    *reference scenario*. Actual stage arrivals are correlated, so this is not
    a probabilistic bound on the event engine. The remaining fluid workload is
    [b+B+(load-F)u]+. No stationarity or rho<1 assumption is required.
    """
    flow=np.asarray(flow,float);d=np.asarray(work_rate,float);cpu=np.asarray(cpu_capacity,float)
    b=np.asarray(committed_work,float);w=np.asarray(stage_job_work,float)
    if window<=0 or quadrature_points<1 or int(quadrature_points)!=quadrature_points:raise ValueError('Invalid finite-window quadrature')
    if w.shape!=d.shape or np.any(w<0) or not np.isfinite(w).all():raise ValueError('Invalid stage job work')
    total=float(d.sum());second=float(d@w/total) if total>0 else 0.
    burst=np.sqrt(window*cpu*second)
    times=(np.arange(int(quadrature_points))+.5)*window/int(quadrature_points)
    q=np.maximum(0,b[:,None]+burst[:,None]+(flow.sum(0)-cpu)[:,None]*times)
    area=q.mean(1)*window
    intercept=b+burst;slope=flow.sum(0)-cpu
    drain=np.full(len(cpu),float(window));decreasing=slope<0
    drain[decreasing]=np.minimum(window,intercept[decreasing]/(-slope[decreasing]))
    exact_area=intercept*drain+.5*slope*drain**2
    seconds=float(area.sum()/(window*total)) if total>0 else 0.
    return dict(burst=burst,area=area,seconds=seconds,cost=10.*seconds,times=times,
                second_to_first_work_moment=second,exact_area=exact_area,
                exact_seconds=float(exact_area.sum()/(window*total)) if total>0 else 0.,
                quadrature_area_error=exact_area-area,
                quadrature_area_error_bound=np.abs(slope)*(window/int(quadrature_points))**2/8.)


def decode_capacity_scores(relative_scores, marginal, curvature, stage_resources, node_capacity,
                           work_rate, cpu_capacity, *, stage_job_work, committed_work=None,
                           window=24., quadrature_points=24, time_limit=30.):
    """EXP125R1 one MILP: learned utility minus finite workload-area cost.

    The slack is CPU *work*, not a normalized amount above rho=1. It covers
    near-capacity burst drainage as well as overload and existing commitments.
    Every original legal X has a feasible flow and finite epigraph slack. There
    is no hard CPU cut, replica quota, fallback or action rejection. The original
    reward is untouched; this is an explicitly approximate policy parameterization.
    """
    import time
    from scipy.sparse import lil_matrix, vstack
    started=time.perf_counter();a=np.asarray(relative_scores,float);k,n=a.shape;p=k*n
    b=np.zeros(n) if committed_work is None else np.asarray(committed_work,float)
    m=np.asarray(marginal,float);curve=np.asarray(curvature,float)
    qn=int(quadrature_points)
    if qn!=quadrature_points or qn<1 or window<=0 or time_limit<=0:raise ValueError('Invalid capacity solver options')
    a,spec,cap,d,cpu,b,xi,yi,base,lo,hi,obj,bounds,integral=_capacity_program(a,m,curve,stage_resources,node_capacity,work_rate,cpu_capacity,b,n*qn)
    zero_flow=np.zeros((k,n));proxy=workload_area_proxy(zero_flow,d,cpu,b,stage_job_work,window=window,quadrature_points=qn)
    burst=proxy['burst'];times=proxy['times'];ri=3*p+np.arange(n*qn).reshape(n,qn)
    mat=lil_matrix((n*qn,len(obj)));upper=np.empty(n*qn);r=0
    for node in range(n):
        for j,t in enumerate(times):
            mat[r,yi[:,node]]=d*t;mat[r,ri[node,j]]=-1
            upper[r]=cpu[node]*t-b[node]-burst[node];r+=1
    if d.sum()>0:obj[3*p:]=10./(qn*d.sum())
    result=milp(obj,integrality=integral,bounds=bounds,
        constraints=LinearConstraint(vstack((base,mat)).tocsc(),np.r_[lo,np.full(n*qn,-np.inf)],np.r_[hi,upper]),
        options={'time_limit':float(time_limit),'mip_rel_gap':0.})
    if not result.success or result.x is None:raise RuntimeError(f'Capacity MILP failed: {result.status}: {result.message}')
    x=result.x[:p].reshape(k,n)>.5;used=x.T@spec
    if not x.any(1).all() or np.any(used>cap+1e-7) or np.max(np.abs(result.x[:p]-x.ravel()))>1e-6:raise AssertionError('Capacity solve violated original legal constraints')
    flow=result.x[p:2*p].reshape(k,n)*d[:,None]
    proxy=workload_area_proxy(flow,d,cpu,b,stage_job_work,window=window,quadrature_points=qn)
    count=x.sum(1);position=float((a*x).sum());cu=m*count-curve*count*(count-1)/2
    cert=cpu_load_certificate(x,d,cpu,b,window)
    # cpu_weight is retained for old logging consumers, not a tuned beta.
    return CapacityLayout(x,float(-result.fun),used,int(result.status),float(result.mip_gap),flow,
        np.maximum((flow.sum(0)+b/window)/cpu-1,0),cert['rho'],time.perf_counter()-started,1.,
        position,cu,float(proxy['cost']),burst,proxy['area'],proxy['seconds'],flow.sum(0)+b/window)


def diagnose_legal_cpu_opportunity(stage_resources,node_capacity,work_rate,cpu_capacity,
                                   *,committed_work=None,window=24.,time_limit=30.,
                                   scores=None,marginal=None,curvature=None,max_rho=None):
    """OFFLINE ONLY: best legal minmax rho, or best utility under a declared rho.

    This is an existence/quality diagnostic. Never called by a policy decode,
    never used as a teacher label or runtime alternative candidate.
    """
    from scipy.sparse import lil_matrix,vstack
    import time
    started=time.perf_counter();d=np.asarray(work_rate,float);cpu=np.asarray(cpu_capacity,float)
    k=len(d);n=len(cpu);p=k*n;b=np.zeros(n) if committed_work is None else np.asarray(committed_work,float)
    a=np.zeros((k,n)) if scores is None else np.asarray(scores,float)
    m=np.zeros(k) if marginal is None else np.asarray(marginal,float)
    curve=np.ones(k) if curvature is None else np.asarray(curvature,float)
    a,spec,cap,d,cpu,b,xi,yi,base,lo,hi,obj,bounds,integral=_capacity_program(a,m,curve,stage_resources,node_capacity,d,cpu,b,1)
    mat=lil_matrix((n,len(obj)))
    for node in range(n):mat[node,yi[:,node]]=d;mat[node,-1]=-cpu[node]
    if max_rho is None:obj[:]=0;obj[-1]=1.
    else:bounds.ub[-1]=float(max_rho)
    result=milp(obj,integrality=integral,bounds=bounds,
        constraints=LinearConstraint(vstack((base,mat)).tocsc(),np.r_[lo,np.full(n,-np.inf)],np.r_[hi,-b/window]),
        options={'time_limit':float(time_limit),'mip_rel_gap':0.})
    if not result.success or result.x is None:
        return dict(success=False,status=int(result.status),message=str(result.message),seconds=time.perf_counter()-started)
    x=result.x[:p].reshape(k,n)>.5;flow=result.x[p:2*p].reshape(k,n)*d[:,None]
    count=x.sum(1);utility=float((a*x).sum()+(m*count-curve*count*(count-1)/2).sum())
    return dict(success=True,matrix=x,flow=flow,rho=float(result.x[-1]),utility=utility,
                resources=x.T@spec,seconds=time.perf_counter()-started,mip_gap=float(result.mip_gap))


def evaluate_capacity_layout(matrix,work_rate,cpu_capacity,stage_job_work,*,committed_work=None,
                             window=24.,quadrature_points=24):
    """Offline fixed-X continuous flow optimum, useful for objective audits."""
    from scipy.sparse import lil_matrix
    x=np.asarray(matrix,bool);d=np.asarray(work_rate,float);cpu=np.asarray(cpu_capacity,float)
    k,n=x.shape;p=k*n;qn=int(quadrature_points)
    if x.shape!=(len(d),len(cpu)) or not x.any(1).all():raise ValueError('Invalid fixed layout')
    b=np.zeros(n) if committed_work is None else np.asarray(committed_work,float)
    proxy=workload_area_proxy(np.zeros_like(x,float),d,cpu,b,stage_job_work,window=window,quadrature_points=qn)
    yi=np.arange(p).reshape(k,n);qi=p+np.arange(n*qn).reshape(n,qn)
    eq=lil_matrix((k,p+n*qn));beq=(d>0).astype(float)
    for stage in range(k):eq[stage,yi[stage]]=1
    mat=lil_matrix((n*qn,p+n*qn));upper=np.empty(n*qn);r=0
    for node in range(n):
        for j,t in enumerate(proxy['times']):
            mat[r,yi[:,node]]=d*t;mat[r,qi[node,j]]=-1
            upper[r]=cpu[node]*t-b[node]-proxy['burst'][node];r+=1
    objective=np.r_[np.zeros(p),np.full(n*qn,10./(qn*d.sum()) if d.sum()>0 else 0.)]
    fit=linprog(objective,A_ub=mat.tocsc(),b_ub=upper,A_eq=eq.tocsc(),b_eq=beq,
        bounds=list(zip(np.zeros(p+n*qn),np.r_[x.ravel().astype(float),np.full(n*qn,np.inf)])),method='highs')
    if not fit.success:raise RuntimeError('Fixed-layout capacity proxy failed: '+fit.message)
    flow=fit.x[:p].reshape(k,n)*d[:,None]
    return dict(flow=flow,**workload_area_proxy(flow,d,cpu,b,stage_job_work,window=window,quadrature_points=qn))
