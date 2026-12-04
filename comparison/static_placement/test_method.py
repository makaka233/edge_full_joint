"""Exact tiny enumeration, true genetic operators, no physical time."""
import itertools
import numpy as np
from .constraints import Constraints
from .fitness import Inputs,Fitness,response_table
from .method import gass


def run(budget):
    spec=np.array([[2.,1.],[1.,2.]])
    cap=np.array([[3.,3.],[2.,3.],[3.,2.]])
    paths=np.array([[0.,.03,.06],[.03,0.,.02],[.06,.02,0.]])
    data=Inputs(np.array([5.,10.,20.]),np.full(3,40.),np.array([[2.,1.,.5,2.,1.],[4.,.5,.2,1.,2.]]),paths,[[0,1]],spec,cap)
    counts=np.array([[5],[3],[2]]);c=Constraints(spec,cap);fitness=Fitness(data,counts);valid=[]
    for bits in itertools.product((0,1),repeat=6):
        x=np.array(bits,bool).reshape(2,3)
        manual=(all(any(x[k]) for k in range(2)) and all(sum(int(x[k,n])*spec[k,j] for k in range(2))<=cap[n,j] for n in range(3) for j in range(2)))
        assert c.legal(x)==manual
        if not manual:continue
        table=[]
        for access in range(3):
            source=access;t=1/40
            for k in (0,1):
                dst=min(np.flatnonzero(x[k]),key=lambda n:(paths[source,n]*data.stages[k,1],n))
                t+=paths[source,dst]*data.stages[k,1]+data.stages[k,0]/data.cpu[dst];source=dst
            table.append(t)
        np.testing.assert_allclose(response_table(data,x)[:,0],table,atol=1e-14,rtol=0)
        assert abs(fitness(x)-sum(t*n for t,n in zip(table,[5,3,2]))/10)<1e-14
        valid.append((fitness(x),x))
    optimum=min(v[0] for v in valid);rng=np.random.default_rng(17)
    for _,a in valid:
        for n in range(3):assert c.legal(c.regenerate_node(a,n,rng))
        for _,b in valid:
            for cut in range(3):
                u,v,ok=c.crossover(a,b,cut);assert c.legal(u) and c.legal(v)
    b={**budget,'generations':60};one=gass(data,c,counts,valid[0][1],b,712003);two=gass(data,c,counts,valid[0][1],b,712003)
    assert one['matrix']==two['matrix'] and one['history']==two['history'] and one['operations']==two['operations']
    assert one['fitness']>=optimum-1e-14
    return dict(passed=True,physical_gs=0,all_binary_matrices=64,legal_matrices=len(valid),
        exact_optimum=optimum,GA_objective=one['fitness'],absolute_gap=one['fitness']-optimum,
        reproducible=True,operations=one['operations'],all_objectives_independently_recomputed=True,
        distinct_legal_replica_counts=sorted({int(x.sum()) for _,x in valid}))
