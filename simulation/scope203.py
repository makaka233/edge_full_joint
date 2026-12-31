"""System-wide audit of the prior and abstract physical laws, no new traffic."""
import json
import numpy as np
from training.physical203 import ROOT,make


def system(seed,profile):
    w=make(seed,1,profile)
    base=make(seed,1,'matched')
    for k in ('ram','ssd','cpu','bw','demand','routes','prop','subscriptions','terminals'):
        if k in ('bw','cpu'):
            np.testing.assert_allclose(w[k],base[k],rtol=1e-14,atol=0)
        else:
            np.testing.assert_array_equal(w[k],base[k])
    start=w['offset'][:-1]
    idx=w['biz']
    demand=w['demand'][:16].mean(0)
    rate=demand.sum(0)
    capacity=w['cpu'][:48].mean(0)
    solo=w['work']/w['p'][:,None]
    fit=np.logical_and.reduce([np.add.reduceat(w[k],start)[:,None]<=w[c]
                               for k,c in [('r','ram'),('s','ssd')]])
    each=np.logical_and.reduce([w[k][:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
    partial=(~fit)&np.minimum.reduceat(each,start,axis=0)
    count=fit.sum(0)
    part=np.add.reduceat(np.where(each,solo,np.inf).min(1),start)
    whole=np.where(fit,np.add.reduceat(solo,start,axis=0),np.inf).min(1)
    # The following are physical opportunity measures. No D or S policy
    # is selected and there is no contention or reuse of future information.
    up=0.008+w['inputs']*8*2**20*np.log(3)/80e6
    def weighted(a):return float(np.average(a,weights=rate))
    def ms(a):return weighted(a)*1e3
    entry=ms(up)
    def cuts(allowed):
        link=(w['routes']/w['bw'][:48].mean(0)).max(-1)
        best=[]
        for b,lo in enumerate(start):
            tail=np.zeros(len(capacity))
            for i in range(w['offset'][b+1]-1,lo-1,-1):
                size=w['data'][i-1] if i>lo else w['inputs'][b]
                cost=np.where(allowed[i],solo[i]+tail,np.inf)
                tail=(link*size+w['prop']+cost).min(1)
            best.append(tail@demand[:,b]/rate[b])
        return ms(best)+entry
    min_read=rate@np.add.reduceat(w['scan_mib'],start)*2**20/1.e9
    min_math=rate@np.add.reduceat(w['mat_gflop'],start)
    return dict(seed=seed,profile=profile,service_count=len(rate),stages=len(idx),hosts=len(count),
      complete_per_node=count.tolist(),hosts_per_service=fit.sum(1).tolist(),
      empty=int((count==0).sum()),empty_cpu=capacity[count==0].sum(),cores=capacity.sum(),
      selective=int(((count>0)&(count<len(rate))).sum()),positions=fit.size,whole=int(fit.sum()),
      partial=int(partial.sum()),terminals=int(w['terminals'].sum()),subscriptions=int(w['subscriptions'].sum()),
      req_s=rate.sum(),whole_ram_gib=float(w['r'].sum()),whole_ssd_gib=float(w['s'].sum()),
      ram_gib=w['ram'].sum(),disk_gib=w['ssd'].sum(),read_gbs=min_read,math_gflops=min_math,
      mark_work=(rate[idx]@w['work'].min(1))/capacity.sum(),
      logical_gbits=(rate[idx]@w['data'])*8*2**20/1.e9,
      nominal_upload=entry,split_compute=ms(part),colocated_compute=ms(whole),
      free_split=cuts(each),free_whole=cuts(fit[idx]),
      partial_cpu_share=(rate@partial@capacity)/(rate.sum()*capacity.sum()),
      # A diagnostic for compulsory coexecution ONLY. Our actual S can switch
      # replicas, so this statistic can never qualify an environment.
      colocated_slack_ms=0.8*(ms(whole)+entry)-max(200.,(ms(part)+entry)/.85))


def run(profile):
    rows=[system(seed,profile) for start in [2034401,2034501] for seed in range(start,start+8)]
    for block in (rows[:8],rows[8:]):
        def total(k):return sum(r[k] for r in block)
        print(profile,block[0]['seed'],'hosts,zero,selective,partial,pairs,min_count,min_hosts,unusable_cpu%',
              *[total(k) for k in ('hosts','empty','selective','partial','positions')],
              min(min(r['complete_per_node']) for r in block),min(min(r['hosts_per_service']) for r in block),
              round(100*total('empty_cpu')/total('cores'),2))
        print('upload split colocated free_split free_whole same_site_slack partial_cpu_share',*[round(sum(r[k]*r['req_s'] for r in block)/total('req_s'),4)
              for k in ('nominal_upload','split_compute','colocated_compute','free_split','free_whole','colocated_slack_ms','partial_cpu_share')])
    return rows


def sized_audit(profile='sized'):
    from training.physical203 import observation
    result=[]
    for start in (2034401,2034501):
     for seed in range(start,start+8):
      w=make(seed,1,profile)
      t=w['supply_audit']
      n=len(w['ram'])
      lo=w['offset'][:-1]
      fit=np.logical_and.reduce([np.add.reduceat(w[k],lo)[:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
      each=np.logical_and.reduce([w[k][:,None]<=w[c] for k,c in [('r','ram'),('s','ssd')]])
      partial=(~fit)&np.minimum.reduceat(each,lo,axis=0)
      rate=w['demand'][:16].mean(0).sum(0)
      peer=make(seed,1,'separated')
      if profile=='diverse':
          old=make(seed,1,'sized')
          for key in ('data','inputs','p','offset','scan_mib','mat_gflop','scalar_ms','terminals','subscriptions'):
              np.testing.assert_array_equal(w[key],old[key])
          for key in ('r','s'):
              np.testing.assert_allclose(np.add.reduceat(w[key],lo),np.add.reduceat(old[key],lo),rtol=1.e-13)
          ids=np.argmin(w['work'],1)
          t.update(preferred=int(len(np.unique(ids))),host_vectors=int(len(np.unique(w['work'].T,axis=0))),
                   ports25=int(np.count_nonzero(w['nic_gbps']==25.)))
      np.testing.assert_array_equal(peer['demand'],w['demand'][:,:t['regions']])
      assert (fit.any(1).all() and fit.any(0).all() and (w['s']>=w['r']).all() and
              t['ingress_upper_gbps']<t['min_link_gbps'] and t['peak_core_s']<=t['min_core_s']+1.e-7 and
              np.all(w['demand'].sum((1,2))<=t['peak_rps']+1.e-7))
      assert not any(k in observation(w) for k in ('supply_audit','baseline','subscriptions'))
      t.update(seed=seed,types=len(lo),stages=len(each),subscribers=int(w['terminals'].sum()),
         combinations=fit.size,partial=int(partial.sum()),minimum=int(fit.sum(0).min()),places=int(fit.sum(1).min()),
         selective=int((~fit.all(0)).sum()),actual_rps=rate.sum(),
         gbps_logical=rate[w['biz']]@w['data']*8*2**20/1e9,
         cpu_fraction=(rate[w['biz']]@w['work'].min(1))/w['cpu'][:48].mean(0).sum())
      result.append(t)
      print(seed,t['regions'],n,t['minimum'],t['places'],t['selective'],t['partial'],round(t['actual_rps']),round(t['gbps_logical']),round(t['cpu_fraction'],3),flush=True)
    path=ROOT/('supply14.json' if profile=='diverse' else 'supply12.json')
    if path.exists():
        assert json.loads(path.read_text())==result
    else:
        with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    import sys
    if sys.argv[1:] in (['sized'],['diverse']):
        sized_audit(sys.argv[1])
        sys.exit(0)
    rows={p:run(p) for p in ('matched','products','abstract','separated')}
    with (ROOT/'scope_joint.json').open('x',encoding='utf8') as output:
        json.dump(rows,output,indent=2,allow_nan=False)
