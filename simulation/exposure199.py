"""Paired physical checks before comparing real wired costs."""
import numpy as np
import json

from simulation import supply199
from simulation.products199 import make, unprovisioned
from simulation.world199 import make as original
from simulation.control199 import choose, POLICIES
from training.physical199 import ROOT, observation
from simulation.supply199 import SEEDS


def audit(w,seed):
    ref=original(seed,14)
    for key in set(ref)-{'r','s','ref_r','ref_s','data','bw','nic_gbps','nominal_bw'}:
        np.testing.assert_array_equal(w[key],ref[key])
    n=len(w['ram'])
    np.testing.assert_array_equal(w['bw'][:,n*2:],ref['bw'][:,n*2:])
    np.testing.assert_allclose(w['bw']/w['nominal_bw'],ref['bw']/ref['nominal_bw'])
    assert np.all(w['nic_gbps']>=ref['nic_gbps'])
    rate=w['demand']
    desired=rate @ w['data'][w['offset'][1:]-1]
    supply=w['bw'][:,n:2*n].reshape(-1,3,n).mean(axis=1)
    blocks=lambda a:a.reshape(84,16,n).mean(1)
    def risk(d):
        return [float(np.max(d/supply)),float(np.max(blocks(d)/blocks(supply))),
                int(np.sum(blocks(d)>blocks(supply))),float(np.max(d.mean(0)/supply.mean(0)))]
    s=w['offset'][:-1]
    incoming=np.empty_like(w['data'])
    incoming[s]=w['inputs']
    mask=np.ones(len(incoming),bool)
    mask[s]=False
    incoming[mask]=w['data'][:-1][mask[1:]]
    throughput=(incoming + w['data'])/w['work'].min(1)*w['p']
    out=dict(seed=seed,rate=float(rate.sum()/len(rate)),
             # Every return external, no local last stage, no competing flows.
             return_all_remote=risk(desired), io_mib_s_at_cap=throughput.tolist(),
             local_return={}, upgraded=int((w['nic_gbps']>ref['nic_gbps']).sum()))
    lam=rate.mean(0)
    for arm in POLICIES:
        x=choose(arm,observation(w))
        last=x[w['offset'][1:]-1]
        complete=np.minimum.reduceat(x,w['offset'][:-1],axis=0)
        # If no last-stage copy, return volume has to enter over this NIC.
        must=(rate*((1-last)*w['data'][w['offset'][1:]-1,None]).T).sum(2)
        # Provisioned host choices for a whole-chain policy. True service
        # demand under flexible scheduling can move to partial chains.
        out['local_return'][arm]=dict(final_mandatory=risk(must),
                source_with_last=float((lam*last.T).sum()/lam.sum()),
                source_with_all=float((lam*complete.T).sum()/lam.sum()),
                whole_choice_count=complete.sum(1).tolist(),
                nominal_return_mib_s=float(must.sum()/len(must)),
                ram=float((w['r']@x).sum()/w['ram'].sum()),
                disk=float((w['s']@x).sum()/w['ssd'].sum()))
    return out


def main():
    supply199.main(make,'supply_delivery')
    rows=[audit(make(s,14),s) for s in SEEDS]
    print('seed,all remote(max 15min, max 4h, count>1 at 4h, max 14d), largest compulsory return risk')
    for r in rows:
        print(r['seed'],r['return_all_remote'],np.max([v['final_mandatory'] for v in r['local_return'].values()],axis=0))
    path=ROOT/'supply_products'/'exposure.json'
    path.write_text(json.dumps(rows,allow_nan=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
