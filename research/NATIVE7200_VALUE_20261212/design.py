"""Offline references and current-information rule; never used by the agents."""
import numpy as np
from edge_joint.native7200.deployment_resources import (RAM_STAGE,SSD_STAGE,RAM_NODE,
    SSD_NODE,holding_cost,switch_cost,legal)
from edge_joint.native7200.formal_observation import INPUT,WORK,CPU,PATHS,STAGE_SERVICE

STATIC=('initial','final','cpu12','g8','g12','g16')
ARMS=STATIC+('current','learned','offline')
HOLD=.08*2/32*(RAM_STAGE[:,None]/RAM_NODE+SSD_STAGE[:,None]/SSD_NODE)
SOLO=INPUT[:,None,None]*PATHS[None,:,:]+WORK[:,None,None]/CPU


class Estimate:
    def __init__(self,demand):
        self.share=demand[:,STAGE_SERVICE].T/demand.sum()
        self.work=float(demand.sum(0)[STAGE_SERVICE]@WORK)
        self.queue=self.share.sum(1)*self.work*WORK

    def price(self,x):
        nearest=np.where(x[:,None,:],SOLO,np.inf).min(2)
        return float(10*((self.share*nearest).sum()+(self.queue/(x@CPU)**2).sum())+holding_cost(x))

    def grow(self,mode):
        # Each pass considers one more copy per stage. A last pass with no
        # improving feasible addition ends the unrestricted current rule.
        x=np.zeros((28,32),bool)
        ram=RAM_NODE.copy()
        ssd=SSD_NODE.copy()
        best=np.full((28,32),np.inf)
        capacity=np.zeros(28)
        snapshots={}
        for count in range(1,33):
            prev=x.copy()
            for k in range(28):
                valid=(~x[k]) & (ram>=RAM_STAGE[k]-1e-9) & (ssd>=SSD_STAGE[k]-1e-9)
                if not valid.any():
                    if mode=='current' and count>1:
                        continue
                    raise ValueError((mode,count,k))
                scores=10*(self.share[k]@np.minimum(best[k,:,None],SOLO[k])+
                           self.queue[k]/(capacity[k]+CPU)**2)+HOLD[k]
                if mode=='cpu':
                    scores=-CPU
                node=int(np.argmin(np.where(valid,scores,np.inf)))
                if mode=='current' and count>1:
                    original=10*(self.share[k]@best[k]+self.queue[k]/capacity[k]**2)
                    if scores[node]>=original:
                        continue
                x[k,node]=True
                ram[node]-=RAM_STAGE[k]
                ssd[node]-=SSD_STAGE[k]
                best[k]=np.minimum(best[k],SOLO[k,:,node])
                capacity[k]+=CPU[node]
            assert legal(x)
            if mode=='cpu' and count==12:
                return x
            if mode=='grid' and count in (8,12,16):
                snapshots['g'+str(count)]=x.copy()
                if count==16:
                    return snapshots
            if mode=='current' and np.array_equal(prev,x):
                return x
        assert mode=='current'
        return x


def dp(rewards,layouts,old=None):
    """Static period scores as surrogate only. Rows are periods, columns layouts."""
    rewards=np.asarray(rewards,float)
    cost=np.array([[switch_cost(i,j) for j in layouts] for i in layouts])
    value=rewards[0].copy()
    if old is not None:
        value-=cost[old]
    back=[]
    for row in rewards[1:]:
        transitions=value[:,None]-cost
        back.append(transitions.argmax(0))
        value=row+transitions.max(0)
    path=[int(value.argmax())]
    for pred in reversed(back):
        path.append(int(pred[path[-1]]))
    return path[::-1],float(value.max())
