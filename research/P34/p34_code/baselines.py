"""Nontrained physics-sign baselines on frozen native A/B holdout pairs."""
from __future__ import annotations
import argparse,json,csv
import numpy as np
from pathlib import Path
from phase34.structural_critic import read_rows,prepare,prediction_metrics,LABELS

def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    rows=read_rows(args.validation); x,y,groups,meta=prepare(rows)
    id=lambda name:LABELS.index(name)
    preds={
        'smaller_mean_CPU_seconds':-x[:,id('stage_cpu_mean')],
        'lower_CPU_load_concentration':-x[:,id('cpu_load_l2')],
        'fewer_replicas':-x[:,id('replicas')],
        'shorter_stage_link_distance':-x[:,id('chain_path')],
    }
    record={}
    for name,p in preds.items():
        record[name]={'all':prediction_metrics(y,p),'count_preserved':prediction_metrics(y[x[:,id('replicas')]==0],p[x[:,id('replicas')]==0])}
    (args.out/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    print('P34_HEURISTICS',json.dumps(record,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--validation',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
