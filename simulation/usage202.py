"""Independent usage of a random service set. No normalisation across services."""
import numpy as np
from scipy.spatial.distance import cdist
from simulation.catalog201 import make as products
from simulation.world199 import _stream, _ou

PROFILES=('subscribers','nested')


def _indices(w):
    """Resident, directly indexed arrays. Only accessed records are transferred."""
    # One graph CSR and quantised input, half-precision target features,
    # separate 64-d label keys. F lookup and rank use different tables.
    v,e=111059956,1615685872
    items=40_000_000
    tables={'E':(v*128+4*e+8*(v+1),v*128*2,v*64),
            'F':(items*768,items*2*128*2)}
    for b,name in enumerate(w['names']):
        if name not in tables:
            continue
        sl=slice(*w['offset'][b:b+2])
        base=np.asarray(tables[name])/2**30
        # Existing private records remain installed. Do not allocate the
        # hot index again when already represented by a larger file.
        w['ref_r'][sl]=base
        w['ref_s'][sl]=np.maximum(w['ref_s'][sl],base)
        w['r'][sl]=w['scale'][b]*base
        w['s'][sl]=w['scale'][b]*w['ref_s'][sl]


def make(seed,days=1,profile='subscribers'):
    if profile not in PROFILES:
        raise ValueError(profile)
    # Shared fleet and service identities. The extension does not reassign
    # requests already made by any terminal to one of the original families.
    w=products(seed,days,'diversity' if profile=='subscribers' else 'eight')
    _indices(w)
    ids=w['family']
    t,n,_=w['demand'].shape
    terminals=w['sources']
    r=_stream(seed,401)
    take=r.uniform(1/8,1/4,12)
    frequency=r.uniform(.008,.012,12)
    contracts=np.stack([_stream(seed,410+b).binomial(terminals,take[b]) for b in range(12)],1)
    baseline=contracts*frequency
    # Recover common regional activity (including calendar) only. Discard
    # the fixed-volume allocation among products. Service innovations
    # have zero-mean fractional effect and do not control other products.
    activity=w['regional_activity']
    spatial=np.linalg.cholesky(np.exp(-cdist(w['xy'],w['xy'])/w['demand_km']))
    field=np.stack([_ou(_stream(seed,430+int(b)),t,w['demand_hours'],.25,n)@spatial.T
                    for b in ids],axis=-1)
    rates=baseline[:,ids][None,:,:]*activity[:,:,None]*(1+w['demand_sd']*np.tanh(field))
    w.update(terminals=terminals,subscriptions=contracts[:,ids].astype(np.int32),
             subscribe_p=take[ids],call_hz=frequency[ids],baseline=baseline[:,ids],
             demand=np.ascontiguousarray(rates))
    # Size each direction of the access switch port on the full signed
    # service portfolio, prior to observing private local activity.
    full=products(seed,1,'diversity') if profile=='nested' else w
    outgoing=baseline[:,full['family']]@full['inputs']
    incoming=baseline[:,full['family']]@full['data'][full['offset'][1:]-1]
    peak=(1+w['day_amp'])*(1+w['week_amp'])*1.25*(1+w['demand_sd'])
    need=np.maximum(incoming,outgoing)*peak*(8.*2**20/1e9)/.6
    speeds=np.array([1.,2.5,10.])
    idx=np.searchsorted(speeds,need)
    if (idx>=len(speeds)).any():
        raise ValueError('contract beyond supported NICs')
    ports=np.maximum(w['initial_nic'],speeds[idx])
    mult=np.tile(ports/w['nic_gbps'],2)
    w['bw'][:,:2*n]*=mult
    w['nominal_bw'][:2*n]*=mult
    w.update(nic_gbps=ports,contract=need)
    return w
