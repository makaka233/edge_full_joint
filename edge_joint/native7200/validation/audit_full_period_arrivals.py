#!/usr/bin/env python3
"""Full 7200s original LongDemandWorld vs FormalDemand request-key parity.

Uses the exact original SHA-verified class AST imported by the source direct tests.
This is an EXTERNAL demand audit, not simulated RL training or physics parity.
The output records sha256 of every real (time,UID,access,service) tuple.
"""
from __future__ import annotations
import argparse,hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np
from ..paths import PROJECT, PACKAGE, CONFIG, NATIVE, RESULTS, TESTS, FIXTURES
ROOT=PROJECT
from .reference_demand import ref_world_and_plan
from ..formal_demand import H

def digest_pairs(rows):
    h=hashlib.sha256()
    for r in rows:h.update(struct.pack('<dQii',float(r.time),int(r.user),int(r.access),int(r.service)))
    return h.hexdigest()

def audit(seed,periods):
    original,adapted=ref_world_and_plan(seed,336)
    src_rng=np.random.default_rng(seed+9202);new_rng=np.random.default_rng(seed+9202)
    audit=[]
    for p in range(periods):
        start=p*H;end=start+H
        before=time.perf_counter()
        src=original.arrivals(start,end,src_rng)
        dst=adapted.arrivals(start,end,new_rng)
        assert len(src)==len(dst),(seed,p,'number of arrivals',len(src),len(dst))
        for k,(a,b) in enumerate(zip(src,dst)):
            assert (a.time,a.user,a.access,a.service)==(b.time,b.user,b.access,b.service),(
                seed,p,k,vars(a),vars(b))
        receipt=dict(seed=seed,gs=p,source_arrivals=len(src),adapted_arrivals=len(dst),
            source_sha256=digest_pairs(src),adapted_sha256=digest_pairs(dst),
            elapsed_s=round(time.perf_counter()-before,2))
        assert receipt['source_sha256']==receipt['adapted_sha256']
        audit.append(receipt)
        print('PASS_FULL_7200S_DEMAND',json.dumps(receipt),flush=True)
        if p<periods-1:original.advance();adapted.advance()
    return audit

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=[13,14]);ap.add_argument('--periods',type=int,default=2)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    result=[r for seed in a.seeds for r in audit(seed,a.periods)]
    o=dict(status='PASS',scope='demand source, not physics source',actual_GS_per_seed=a.periods,
           comparison=result,total_arrivals=sum(r['source_arrivals'] for r in result))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
