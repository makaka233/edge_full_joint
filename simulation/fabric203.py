"""REBUILD203 P19. Matched fabrics for an identifiable contention contrast."""
import numpy as np
from scipy.special import ndtr
from simulation.world203 import _ou, _stream
from simulation.fleet203 import sized


def fabric(seed,days,replica):
    """Identical idle paths in the pair, different resource incidence.

    A persistent transport association per ordered host pair, equal-cost
    forwarding across two spine planes. One background share per direction
    per leaf, equal on the two planes. No simulated actions enter generation.
    """
    w=sized(seed,days,diverse=True)
    n=len(w['ram'])
    xy=w['xy']
    rng=_stream(seed,751)
    ports=w['nic_gbps']
    uplink=max(25.,float(ports.max()))
    # Group nearby sites with a random anchor. At most 3:1 active port sum.
    # An undersubscribed final group is part of the population.
    unassigned=np.ones(n,bool)
    leaf=np.zeros(n,np.int32)
    centers=[]
    for anchor in rng.permutation(n):
        if not unassigned[anchor]:continue
        ix=np.argsort(np.linalg.norm(xy-xy[anchor],axis=1))
        ix=ix[unassigned[ix]]
        width=int(rng.integers(4,9))
        members=ix[:min(width,int(np.count_nonzero(ports[ix].cumsum()<=6*uplink)))]
        leaf[members]=len(centers)
        unassigned[members]=False
        centers.append(xy[members].mean(0))
    assert not unassigned.any()
    centers=np.asarray(centers)
    l=len(centers)
    # Sr and dst share no direction of a host port. The leaf and two
    # co-sited spine switches are transparent forwarding devices.
    span=rng.uniform(1.1,1.5,n)*np.linalg.norm(xy-centers[leaf],axis=1)
    back=rng.uniform(1.1,1.5,l)*np.linalg.norm(centers-xy.mean(0),axis=1)
    a,b=np.where(~np.eye(n,dtype=bool))
    length=np.zeros((n,n))
    length[a,b]=span[a]+span[b]
    cross=leaf[a]!=leaf[b]
    i,j=a[cross],b[cross]
    length[i,j]+=back[leaf[i]]+back[leaf[j]]
    route=np.zeros((n,n,2*n+4*l),np.int32)
    route[a,b,a]=1
    route[a,b,n+b]=1
    plane=_stream(seed,761+replica).integers(0,2,len(i))
    route[i,j,2*n+2*leaf[i]+plane]=1
    route[i,j,2*n+2*l+2*leaf[j]+plane]=1
    base=uplink*1e9/(8*2**20)
    nominal=np.r_[w['nominal_bw'][:2*n],np.full(4*l,base)]
    bg=_ou(_stream(seed,755),288*days,rng.uniform(15.,120.,2*l),5.,2*l)
    # Background corresponds to the residual available to managed traffic,
    # before sharing among active transfers.
    links=base*(.6+.4*ndtr(bg))
    bw=np.column_stack((w['bw'][:,:2*n],links.repeat(2,axis=1)))
    # Directed resources after the first 2n host ports follow this order.
    e=np.array([(n+u,n+l+v) for u in range(l) for v in (0,1)],np.int32)
    ratio=np.bincount(leaf,weights=ports)/(2*uplink)
    assert ratio.max()<=3 and w['supply_audit']['ingress_upper_gbps']<.6*min(ports.min(),uplink)
    w.update(leaf=leaf,leaf_xy=centers,access_km=span,
             edge=np.vstack([e,e[:,::-1]]),edge_km=np.tile(back.repeat(2),2),
             routes=route,prop=length/2.e5,nominal_bw=nominal,bw=bw)
    w['supply_audit'].update(leaves=l,uplink_gbps=uplink,oversubscription=ratio.tolist(),
        min_link_gbps=float(.6*min(ports.min(),uplink)))
    return w


def paired(seed,days=1):
    """Check every host pair and frame without allocating a 4D trace."""
    a,b=[fabric(seed,days,v) for v in (0,1)]
    n=len(a['ram'])
    for key in a:
        if key=='routes':continue
        if isinstance(a[key],dict):assert a[key]==b[key]
        else:np.testing.assert_array_equal(a[key],b[key])
    for w in (a,b):
        route=w['routes']
        topo=w['leaf']
        i,j=np.where(~np.eye(n,dtype=bool))
        assert (route[i,j,i]==1).all() and (route[i,j,n+j]==1).all()
        assert (route.sum(2)==(2*(~np.eye(n,dtype=bool))+2*(topo[:,None]!=topo))).all()
        assert not (route[np.arange(n),np.arange(n)]).any()
        u,v=np.nonzero(topo[:,None]!=topo)
        up=2*n+2*topo[u]
        down=2*n+2*len(w['leaf_xy'])+2*topo[v]
        plane=route[u,v,up+1]
        assert np.all(route[u,v,up+plane]) and np.all(route[u,v,down+plane])
        for k in ('bw','nominal_bw'):
            np.testing.assert_array_equal(w[k][...,2*n::2],w[k][...,2*n+1::2])
    np.testing.assert_array_equal(a['routes'][:,:,:2*n],b['routes'][:,:,:2*n])
    # Equality after summing each identical-speed pair proves equality of
    # the isolated bottleneck for every ordered route in every frame.
    def collapsed(w):return w['routes'][:,:,2*n:].reshape(n,n,-1,2).sum(-1)
    np.testing.assert_array_equal(collapsed(a),collapsed(b))
    return a,b
