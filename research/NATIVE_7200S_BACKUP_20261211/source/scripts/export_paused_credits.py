#!/usr/bin/env python3
"""Export only real, fully settled arrival-GS rewards from a *trusted* local checkpoint.

Never creates a reward for the still-pending final GS in a stopped long run.
Only pass checkpoints this project actually generated (PyTorch pickle format).
Export is for engineering evidence, NOT independent evaluation or training.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def export(checkpoint,output):
    checkpoint=Path(checkpoint);output=Path(output)
    manifest=json.loads((checkpoint/'manifest.json').read_text())
    assert manifest['files']['learner.pt']==digest(checkpoint/'learner.pt'),'Checkpoint checksum mismatch'
    assert manifest['files']['physical.bin']==digest(checkpoint/'physical.bin'),'Physics checksum mismatch'
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'accelerated'))
    import torch
    state=torch.load(checkpoint/'learner.pt',map_location='cpu',weights_only=False) # TRUSTED SELF-GENERATED ONLY
    history=sorted(state['history'],key=lambda x:x['gs'])
    engine=state['engine_history']
    total=manifest['next_period']
    assert len(engine)==total and [int(q['gs']) for q in engine]==list(range(total))
    ids=[int(q['gs']) for q in history]
    assert ids==list(range(len(ids))),(ids,'holes or duplicate settled physical credit')
    assert all(q['reward_source']=='FULL_PHYSICAL_ARRIVAL_PERIOD' for q in history)
    assert all(int(q['arrived'])==int(q['completed'])+int(q['timed_out']) for q in history)
    assert len(ids)<=total
    cols=['gs','action','reward_raw','e2e_penalized_ms','arrived','completed','timed_out','replicas','reward_source']
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=cols);w.writeheader();w.writerows({k:q[k] for k in cols} for q in history)
    receipt=dict(status='COMPLETE_PREFIX_ONLY',provenance='saved physical arrival-GS rewards only',
        seed=manifest['seed'],traffic_scale=float(state['demand'].rate_scale),checkpoint_next_period=total,checkpoint_manifest_sha256=digest(checkpoint/'manifest.json'),
        source_learner_sha256=digest(checkpoint/'learner.pt'),
        observed_GS=total,settled_GS=len(ids),pending_GS=list(range(len(ids),total)),
        settled_request_count=sum(q['arrived'] for q in history),
        settled_timeouts=sum(q['timed_out'] for q in history),
        min_raw_reward=min((q['reward_raw'] for q in history),default=None),
        max_raw_reward=max((q['reward_raw'] for q in history),default=None),
        raw_csv_sha256=digest(output),
        warning='Do NOT append a synthetic terminal score or relabel this as a finished 40/168/336 GS run')
    output.with_suffix('.provenance.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    return receipt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(export(a.checkpoint,a.output),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
