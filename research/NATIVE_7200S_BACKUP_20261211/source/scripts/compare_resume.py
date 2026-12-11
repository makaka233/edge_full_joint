#!/usr/bin/env python3
"""Compare two continuous physical training outputs, excluding OS RSS high water."""
from pathlib import Path
import argparse,csv,hashlib,json,sys

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(a,b,seed):
    left,right=Path(a),Path(b)
    names=[f'seed{seed}_raw.csv',f'seed{seed}_engineering.csv']
    result={}
    for name in names:
        p=left/name;q=right/name
        if not p.exists() or not q.exists():raise FileNotFoundError(name)
        x=list(csv.DictReader(p.open()));y=list(csv.DictReader(q.open()))
        if len(x)!=len(y):raise AssertionError(f'{name}: GS length mismatch')
        keys=set(x[0]) if x else set()
        if keys!=(set(y[0]) if y else set()):raise AssertionError(f'{name}: schema mismatch')
        ignored={'rss_max_kib'} if 'engineering' in name else set()
        diffs=[]
        for i,(u,v) in enumerate(zip(x,y)):
            for k in sorted(keys-ignored):
                if u[k]!=v[k]:diffs.append((i,k,u[k],v[k]))
        if diffs:raise AssertionError(f'{name}: first mismatch {diffs[0]} (total {len(diffs)})')
        result[name]=dict(rows=len(x),deterministic_fields_equal=True,
                          exact_bytes=digest(p)==digest(q),left_sha256=digest(p),
                          right_sha256=digest(q),excluded_fields=sorted(ignored))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('continuous');p.add_argument('resumed');p.add_argument('--seed',type=int,default=13)
    args=p.parse_args()
    print(json.dumps(run(args.continuous,args.resumed,args.seed),indent=2))
