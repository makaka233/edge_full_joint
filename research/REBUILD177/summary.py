"""Final observed results, no training or simulator calls."""
import argparse
import json
import numpy as np
from research.REBUILD177.diagnose import ROOT, parse, combine_frozen, block


def outcomes(folder):
    rows,layouts=[],[]
    for p in sorted(folder.glob("*.jsonl")):
        scenario=[json.loads(s) for s in p.read_text("utf8").splitlines()]
        if not scenario or not scenario[-1]['settled']:
            raise ValueError("unfinished frozen trajectory")
        rows.extend(scenario)
        for r in scenario:
            with np.load(folder/r['trace']) as f:
                layouts.append(f['x'])
    counts=np.stack(layouts).sum(-1)
    backlog=np.array([r['boundary_pending'] for r in rows])
    assignment=np.array([r['stage_unfinished'] for r in rows])
    return dict(n=len(rows),periods_gt_10000=int((backlog>10000).sum()),
                periods_gt_100000=int((backlog>100000).sum()),
                backlog_quantiles=np.quantile(backlog,[.5,.9,.95,.99,1]).tolist(),
                copies=counts.mean(0).tolist(),single=(counts==1).sum(0).tolist(),
                end_inventory=assignment.sum(0).tolist(),replicas=float(counts.sum(1).mean()))


def aggregate(source, first, second):
    rows=parse(source,None)
    result=combine_frozen(source,first,second)
    if not result['complete']:
        raise RuntimeError("incomplete")
    before,after=outcomes(first),outcomes(second)
    result.update(before=before,after=after)
    # Every individual external stream fingerprint, including every interior boundary.
    for f in first.glob("initial_*.jsonl"):
        g=second/f.name.replace('initial_', 'trained_')
        def stream(p):
            return [(s['index'],s['draw'],s['arrived'],s['fingerprint']) for s in
                    map(json.loads,p.read_text('utf8').splitlines())]
        if stream(f)!=stream(g):
            raise RuntimeError("unpaired arrivals")
    result['all_inputs_matched']=True
    result['elapsed']=rows[-1]['elapsed']
    result['training']=block(rows,source)
    result['blocks']=[block(rows[k:k+16],source) for k in range(0,len(rows),16)]
    result['seed']=json.loads((source/'run.json').read_text('utf8'))['key']['seed']
    result['norm_gt_10']=sum(r['norm']>10 for r in rows)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',required=True,type=int)
    seed=p.parse_args().seed
    source,first,second=[ROOT/f"{k}_{seed}_a" for k in ('F','E0','EF')]
    result=aggregate(source,first,second)
    (source/'frozen_comparison.json').write_text(json.dumps(result,allow_nan=False,indent=2),'utf8')
    print(json.dumps({k:result[k] for k in ['aggregate','paired','elapsed','seed','norm_gt_10']}))
    for label in ['before','after']:
        print(label,{k:result[label][k] for k in ['n','periods_gt_10000','periods_gt_100000',
                                                  'backlog_quantiles','single','replicas']})
    for b in result['blocks']:
        print(b['upper'],round(b['delay_s'],3),round(b['tv'],4),
              [round(b[k]['ratio'],3) for k in ['total','cpu','wire','long']],
              [round(b['value'][k],3) for k in ('truth_mean','pred_mean','mae')])
