"""Node-group binary chromosomes; feasibility-preserving genetic operators."""
import numpy as np


class Constraints:
    def __init__(self,spec,capacity,tolerance=1e-8):
        self.spec=np.asarray(spec,float);self.capacity=np.asarray(capacity,float);self.tol=tolerance
        self.k=len(spec);self.n=len(capacity)
        assert self.spec.shape==(self.k,2) and self.capacity.shape==(self.n,2)
        assert np.all(self.spec>0) and np.all(self.capacity>0)

    def legal(self,x):
        x=np.asarray(x)
        return (x.shape==(self.k,self.n) and np.isin(x,[0,1]).all() and x.any(1).all()
                and np.all(x.T@self.spec<=self.capacity+self.tol))

    def audit(self,x):
        assert self.legal(x)
        used=x.T@self.spec
        return dict(shape=list(x.shape),replicas=int(x.sum()),stage_replicas=x.sum(1).tolist(),
                    node_used=used.tolist(),node_capacity=self.capacity.tolist(),
                    utilization=(used/self.capacity).tolist(),all_stages_covered=True,legal=True)

    def regenerate_node(self,x,node,rng):
        """Regenerate the node group, reserving sole copies needed by edge-only execution.

        Random inclusion probability is drawn once per group, then each optional
        gene is offered in random order. This is a nonuniform feasible initializer,
        not a replica quota and not a post-optimization repair.
        """
        y=x.copy();essential=x[:,node] & (x.sum(1)==1)
        y[:,node]=essential;used=self.spec[essential].sum(0);density=rng.random()
        for k in rng.permutation(self.k):
            if not y[k,node] and rng.random()<density and np.all(used+self.spec[k]<=self.capacity[node]+self.tol):
                y[k,node]=True;used+=self.spec[k]
        assert self.legal(y)
        return y

    def initialize(self,rng,witness,attempts=128):
        assert self.legal(witness)
        fallback=True
        for _ in range(attempts):
            x=np.zeros((self.k,self.n),bool);free=self.capacity.copy()
            for k in rng.permutation(self.k):
                available=np.flatnonzero(np.all(free+self.tol>=self.spec[k],axis=1))
                if not len(available):break
                node=int(rng.choice(available));x[k,node]=True;free[node]-=self.spec[k]
            if self.legal(x):fallback=False;break
        if fallback:x=np.asarray(witness,bool).copy()
        for node in rng.permutation(self.n):x=self.regenerate_node(x,int(node),rng)
        return x,fallback

    def crossover(self,a,b,cut):
        x=a.copy();y=b.copy();x[:,cut:]=b[:,cut:];y[:,cut:]=a[:,cut:]
        # Every inherited node group already satisfies RAM/SSD. Global coverage
        # is new relative to the paper's cloud fallback; reject, never rebuild.
        if self.legal(x) and self.legal(y):return x,y,True
        return a.copy(),b.copy(),False
