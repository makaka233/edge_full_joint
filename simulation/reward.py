"""Storage constraints, deployment charges and arrival-period system reward."""
import numpy as np

from .native.inputs import ENVIRONMENT, SERVICES, TRAINING

RAM_STAGE = np.array(SERVICES['ram_stage'], dtype=float)
SSD_STAGE = np.array(SERVICES['ssd_stage'], dtype=float)
RAM_NODE = np.array(ENVIRONMENT['ram_node'], dtype=float)
SSD_NODE = np.array(ENVIRONMENT['ssd_node'], dtype=float)
WEIGHTS = TRAINING['reward']


def system_reward(mean_completed_s, holding, switch=0.0):
    return -(WEIGHTS['delay_weight'] * mean_completed_s + holding + switch)


def legal(X):
    X=np.asarray(X,dtype=bool)
    return X.shape==(28,32) and X.any(axis=1).all() and (X.T@RAM_STAGE<=RAM_NODE+1e-6).all() and (X.T@SSD_STAGE<=SSD_NODE+1e-5).all()

def footprint(X):
    X=np.asarray(X,dtype=float)
    return 2/32*np.sum((X.T@RAM_STAGE)/RAM_NODE+(X.T@SSD_STAGE)/SSD_NODE)

def switch_cost(before,after):
    return WEIGHTS['switch_weight'] * (
        footprint((~before) & after) + WEIGHTS['removal_ratio'] * footprint(before & (~after))
    )

def holding_cost(X):
    return WEIGHTS['holding_weight'] * footprint(X)

def project_legal(latent,logits):
    """Deterministic RAM/SSD projection of one complete Bernoulli proposal.

    No replica-count quotas; only cover each stage and actual storage limits.
    Projection is part of the executed D policy, so REINFORCE credits the
    source latent proposal, never an imaginary unexecuted matrix.
    """
    Y=np.asarray(latent,dtype=bool);scores=np.asarray(logits,float)
    if Y.shape!=(28,32):raise ValueError('28x32 required')
    X=np.zeros_like(Y)
    free_ram=RAM_NODE.copy();free_ssd=SSD_NODE.copy()
    # Honor high-score proposed replicas first (unconstrained number).
    proposals=[(float(scores[k,n]),k,n) for k,n in np.argwhere(Y)]
    proposals.sort(key=lambda x:(-x[0],x[1],x[2]))
    for _,k,n in proposals:
        if free_ram[n]+1e-9>=RAM_STAGE[k] and free_ssd[n]+1e-9>=SSD_STAGE[k]:
            X[k,n]=True;free_ram[n]-=RAM_STAGE[k];free_ssd[n]-=SSD_STAGE[k]
    # Repair uncovered stages; if needed, release the lowest-scoring copies
    # not needed for coverage, then install a new candidate to restore cover.
    for k in range(28):
        if X[k].any():continue
        best=None
        for n in np.argsort(-scores[k]):
            if free_ram[n]+1e-8>=RAM_STAGE[k] and free_ssd[n]+1e-8>=SSD_STAGE[k]:
                best=int(n);break
        if best is None:
            # Release optional replicas ordered by smallest score until stage
            # fits; never delete the last replica of any other stage.
            redundant=[(scores[j,n],j,n) for j,n in np.argwhere(X) if X[j].sum()>1]
            for _,j,n in sorted(redundant):
                if X[j].sum()<=1:continue
                X[j,n]=False;free_ram[n]+=RAM_STAGE[j];free_ssd[n]+=SSD_STAGE[j]
                for q in np.argsort(-scores[k]):
                    if free_ram[q]+1e-8>=RAM_STAGE[k] and free_ssd[q]+1e-8>=SSD_STAGE[k]:
                        best=int(q);break
                if best is not None:break
        if best is None:raise ValueError('Could not form legitimate deployment; do not replace with candidate pool')
        X[k,best]=True;free_ram[best]-=RAM_STAGE[k];free_ssd[best]-=SSD_STAGE[k]
    if not legal(X):raise AssertionError('projected matrix violated frozen storage constraints')
    return X
