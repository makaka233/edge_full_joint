from pathlib import Path
import json
import numpy as np
from comparison.report228 import distribution,read
from training.physical228 import ROOT

def inventory(tag):
    p=ROOT/tag
    spec=read(p/'manifest.json')
    ids=range(spec['seed'],spec['seed']+spec['count'])
    data=[read(p/str(i)/'system.json') for i in ids]
    rows=[read(p/str(i)/'fillbalance.json') for i in ids]
    assert all((p/str(i)/'complete.json').exists() for i in ids)
    from scipy.stats import spearmanr
    r={'light':distribution(data,rows),'count':len(data)}
    for label,arr in [
        ('whole_peak_cpu',[max(d['whole_cpu']) for d in data]),
        ('whole_peak_edge',[max(d['whole_link']) for d in data]),
        ('whole_memory',[s[0]/2**30 for w in data for s in w['size']]),
        ('whole_disk',[s[1]/1e9 for w in data for s in w['size']]),
        ('memory',[s[0]/2**30 for w in data for s in w['capacity']]),
        ('disk',[s[1]/1e9 for w in data for s in w['capacity']]),
        ('nominal',[s for w in data for s in w['rated']]),
        ('effective_dram',[s for w in data for s in w['gb_s']]),
        ('real_rho',[z['demand']/(.9*sum(d['rated'])*spec['seconds']) for d,z in zip(data,rows)]),
        ('cpu_peak',[max(z['cpu_load']) for z in rows]),
        ('wire_peak',[max(z['edge_load']) for z in rows]),
        ('memory_usage',[z['resources'][0] for z in rows]),
        ('disk_usage',[z['resources'][1] for z in rows])]:
        r[label]=np.percentile(arr,[0,10,50,90,100]).tolist()
    X=np.concatenate([np.column_stack([w['rated'],w['gb_s'],w['capacity']]) for w in data])
    r['rank_correlation']=spearmanr(X).statistic.tolist()
    r['total_requests']=sum(z['q'] for z in rows)
    r['MB']=sum(z['input'] for z in rows)*125/r['total_requests']
    r['MB_inter']=sum(z['logical'] for z in rows)*125/sum(z['stages']-z['q'] for z in rows)
    r['stage_fraction_cross']=sum(z['transfers'] for z in rows)/sum(z['stages']-z['q'] for z in rows)
    r['byte_fraction_cross']=sum(z['cross'] for z in rows)/sum(z['logical'] for z in rows)
    with (p/'availability.json').open('x') as f:json.dump(r,f,allow_nan=False)
    return r
