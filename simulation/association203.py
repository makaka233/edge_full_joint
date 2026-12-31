"""Conditional randomization of a P14 system. No outcomes in generation."""
import numpy as np
from simulation.world203 import _stream
from simulation.fleet203 import sized

HOST='sku channels nominal_cpu physical_ram ram_fraction ram disk_gb ssd v_cpu v_mem gbps_core mat_rate'.split()
STAGE='p r s scan_mib mat_gflop scalar_ms'.split()


def associated(seed,days):
    w=sized(seed,days,diverse=True)
    host=np.arange(len(w['ram']))
    role=np.arange(len(w['p']))
    h=_stream(seed,801)
    g=_stream(seed,802)
    for speed in np.unique(w['nic_gbps']):
        sites=np.flatnonzero(w['nic_gbps']==speed)
        host[sites]=h.permutation(sites)
    for l,u in zip(w['offset'],w['offset'][1:]):
        # The common interface tensor is shape-preserving within a service.
        assert np.all(w['data'][l:u-1]==w['data'][l]) and w['data'][u-1]==0.
        role[l:u]=g.permutation(role[l:u])
    for k in HOST:w[k]=w[k][host]
    for k in STAGE:w[k]=w[k][role]
    w['work']=np.ascontiguousarray(w['work'][np.ix_(role,host)])
    w['cpu']=np.ascontiguousarray(w['cpu'][:,host])
    w['machine']=host
    w['operator']=role
    # Request generation, links and both directions of the access port
    # stay at the same sites. CPU availability follows the server.
    return w


def transport(w,x,back=False):
    role,host=w['operator'],w['machine']
    if back:role,host=np.argsort(role),np.argsort(host)
    return np.ascontiguousarray(x[np.ix_(role,host)])


def verify_pair(seed):
    from simulation.control203 import verify
    from simulation.simple203 import simple
    a=sized(seed,1,diverse=True)
    b=associated(seed,1)
    op,mach=b['operator'],b['machine']
    for k in HOST:np.testing.assert_array_equal(a[k][mach],b[k])
    for k in STAGE:np.testing.assert_array_equal(a[k][op],b[k])
    for k in ('r','s','work'):
        old=a[k] if k!='work' else a[k][:,mach]
        np.testing.assert_allclose(np.add.reduceat(old,a['offset'][:-1],axis=0),
            np.add.reduceat(b[k],b['offset'][:-1],axis=0),rtol=1.e-13,atol=1.e-14)
    for k in ('demand','terminals','subscriptions','nominal_bw','prop','routes',
              'bw','nic_gbps','offset','inputs','data','biz','xy'):
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(a['cpu'][:,mach],b['cpu'])
    np.testing.assert_array_equal(a['nic_gbps'][mach],b['nic_gbps'])
    np.testing.assert_array_equal(a['work'],transport(b,b['work'],True))
    assert a['supply_audit']==b['supply_audit']
    x=simple(a,seed,False,None)[0]
    y=transport(b,x)
    verify(b,y)
    np.testing.assert_array_equal(x,transport(b,y,True))
    return a,b
