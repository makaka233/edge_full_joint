"""Demand, resource scarcity and optimistic timing diagnostics before dispatch."""
import numpy as np
from simulation.world208 import SCALE, generate
from training.physical207 import inventory, save


def properties(w):
    off = w['offset'][:-1]
    r,s = [np.add.reduceat(w[k],off) for k in ('r','s')]
    def fits(r,s):
        return (r[:,None]<=w['ram'])&(s[:,None]<=w['ssd'])
    fit = fits(r,s)
    stage = fits(w['r'],w['s'])
    rate = w['base'].sum(0)*SCALE
    weight = rate / w['base'].sum()
    def aggregate(x):
        return np.add.reduceat(x,off,axis=0)
    chain = aggregate(w['work'])
    solo = aggregate(np.where(stage,w['work'],np.inf).min(1))
    whole = np.where(fit,chain,np.inf).min(1)
    if not np.isfinite(whole).all():
        raise ValueError('no complete site')
    best = np.argmin(np.where(stage,w['work'],np.inf),axis=1)
    win = w['accelerated'][best]
    n = len(w['ram'])
    return dict(**inventory(w,900), mean_hz=w['base'].sum(), access_sites=(w['users']>0).sum(),
                fastest_staged_ms=1000*(weight@solo)/.775,
                fastest_whole_ms=1000*(weight@whole)/.775,
                optimistic_cpu_pressure=rate@solo/(.775*n),
                whole_optimistic_pressure=rate@whole/(.775*n),
                median_cpu_pressure=rate@np.median(chain,axis=1)/(.775*n),
                expected_logical_mib_long=weight@aggregate(w['data']),
                accelerated_stages=win.sum(), accelerated_nodes=w['accelerated'].sum(),
                mixed_services=(np.logical_or.reduceat(win,off)&~np.logical_and.reduceat(win,off)).sum(),
                ram_only_exclusions=np.sum((r[:,None]>w['ram'])&(s[:,None]<=w['ssd'])),
                service_ram=r,service_ssd=s, matrix_range=np.percentile(w['matrix_rate'],[0,50,100]),
                graph_range=np.percentile(w['graph_rate'],[0,50,100]))


def inspect(path,sha,seeds):
    rows = []
    for seed in seeds:
        row = properties(generate(seed))
        save(path/f'system_{seed}.json',dict(seed=seed,sha=sha,**row))
        rows.append(row)
    keys = [k for k,v in rows[0].items() if np.isscalar(v)]
    p = [0,5,50,95,100]
    dist = {k:np.percentile([r[k] for r in rows],p) for k in keys}
    result = dict(sha=sha,seeds=seeds,percentiles=p,distributions=dist,formal_acceptance=False)
    save(path/'fleet.json',result)
    for k in keys:
        print(k,np.round(dist[k],3))
    return result
