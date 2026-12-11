"""Frozen EXP114 stage/node storage tables, read-only parameter transcription.

Values are rounded to 6 places only for this *separate smoke runner*; use the
original EXP114 JSON when reproducing exact official experiments.
"""
import numpy as np
RAM_STAGE=np.array([.759473,.3125,.15625,.793547,1.527562,.15625,.884473,.313477,.156494,.668547,.313477,.15625,.28125,.28125,.140869,.28125,.625977,.15625,.75,.793547,.15625,.265625,.281494,.140625,.759473,.156494,.759473,.3125])
SSD_STAGE=np.array([.862078,.610222,2.825835,.930226,2.523256,.251511,.862078,.345085,.230065,.930226,.482414,.635365,.343132,.972771,.346794,.343132,.845085,.226143,5.00483,4.68961,.22147,.36303,.344422,.231865,.862078,.222793,.862078,.617314])
RAM_NODE=np.array([40,10,5,22,8,18,44,4,5,40,22,10,8,4,18,44,18,44,10,8,40,5,22,4,18,22,8,40,44,4,5,10],float)
SSD_NODE=np.array([521.401248,178.242623,187.509454,181.500206,246.700624,606.926312,384.485245,369.086294,187.509454,521.401248,181.500206,178.242623,246.700624,369.086294,606.926312,384.485245,606.926312,384.485245,178.242623,246.700624,521.401248,187.509454,181.500206,369.086294,606.926312,181.500206,246.700624,521.401248,384.485245,369.086294,187.509454,178.242623])

def legal(X):
    X=np.asarray(X,dtype=bool)
    return X.shape==(28,32) and X.any(axis=1).all() and (X.T@RAM_STAGE<=RAM_NODE+1e-6).all() and (X.T@SSD_STAGE<=SSD_NODE+1e-5).all()

def footprint(X):
    X=np.asarray(X,dtype=float)
    return 2/32*np.sum((X.T@RAM_STAGE)/RAM_NODE+(X.T@SSD_STAGE)/SSD_NODE)

def switch_cost(before,after):
    return .04*(footprint((~before)&after)+.25*footprint(before&(~after)))

def holding_cost(X):
    return .08*footprint(X)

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
