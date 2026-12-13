#!/usr/bin/env python3
"""Independent source-P9-vs-C++ physical trace comparator (does not generate traces).

Feed JSONL exported by each engine from precisely the same exogenous arrivals,
layout actions and frozen S decisions. Fail closed on missing or divergent fields.
No synthetic rewards, trimming, smoothing, or rate-scale conversion.

Format: each file's first object must be a `kind=manifest` record including
source_commit/physics_sha256/traffic_sha256/policy_sha256/layout_sha256/seed.
Every later object must contain a `kind` and `sequence` and identical field
sets in both traces. Values are compared recursively; floating-point values
are accepted only within a documented absolute/relative tolerance.
"""
from __future__ import annotations
import argparse,hashlib,itertools,json,math
from pathlib import Path

SOURCE_P9_COMMIT='733dbbc77d8e392e33808456efd1ed0297ab64df'
REQUIRED_MANIFEST=('physics_sha256','traffic_sha256','policy_sha256','layout_sha256','seed')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fp:
        for block in iter(lambda:fp.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def recurse_equal(a,b,path,*,abs_tol,rel_tol):
    if isinstance(a,bool) or isinstance(b,bool):
        assert type(a) is type(b) and a==b,(path,a,b)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        assert math.isfinite(float(a)) and math.isfinite(float(b)),(path,'nonfinite')
        if isinstance(a,int) and isinstance(b,int):assert a==b,(path,a,b)
        else:assert math.isclose(a,b,abs_tol=abs_tol,rel_tol=rel_tol),(path,a,b)
    elif isinstance(a,dict) and isinstance(b,dict):
        assert a.keys()==b.keys(),(path,'keys',list(a),list(b))
        for key in a:recurse_equal(a[key],b[key],f'{path}.{key}',abs_tol=abs_tol,rel_tol=rel_tol)
    elif isinstance(a,list) and isinstance(b,list):
        assert len(a)==len(b),(path,'length',len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)):
            recurse_equal(x,y,f'{path}[{i}]',abs_tol=abs_tol,rel_tol=rel_tol)
    else:assert type(a) is type(b) and a==b,(path,a,b)

def compare(source,candidate,*,abs_tol=1e-7,rel_tol=1e-8,minimum_records=1):
    source=Path(source);candidate=Path(candidate)
    counts={};rows=0;manifest=None
    with source.open(encoding='utf8') as x,candidate.open(encoding='utf8') as y:
        for line,(a,b) in enumerate(itertools.zip_longest(x,y),start=1):
            assert a is not None and b is not None,('trace_length_mismatch',line)
            left=json.loads(a);right=json.loads(b)
            assert isinstance(left,dict) and isinstance(right,dict),(line,'object_expected')
            assert left.get('kind')==right.get('kind'),(line,'kind_mismatch')
            kind=left['kind']
            if line==1:
                assert kind=='manifest','First record must be common manifest'
                for field in REQUIRED_MANIFEST:
                    assert field in left and field in right,(field,'missing')
                    assert left[field]==right[field],(field,'source_mismatch',left[field],right[field])
                assert left.get('source_commit')==SOURCE_P9_COMMIT,(line,'invalid P9 source')
                assert right.get('source_commit')==SOURCE_P9_COMMIT,(line,'invalid P9 source')
                recurse_equal(left,right,'manifest',abs_tol=0,rel_tol=0)
                manifest=left
                continue
            assert 'sequence' in left and 'sequence' in right,(line,'missing_sequence')
            assert left['sequence']==rows,(line,'nonconsecutive_reference',left['sequence'])
            assert right['sequence']==rows,(line,'nonconsecutive_candidate',right['sequence'])
            recurse_equal(left,right,f'row{rows}',abs_tol=abs_tol,rel_tol=rel_tol)
            counts[kind]=counts.get(kind,0)+1
            rows+=1
    assert manifest is not None and rows>=minimum_records,('insufficient_checked_records',rows,minimum_records)
    return dict(status='PASS',method='strict ordered source-P9/C++ JSONL recursive comparison',
        source_commit=SOURCE_P9_COMMIT,source_trace_sha256=sha(source),
        candidate_trace_sha256=sha(candidate),comparison_records=rows,
        counts=counts,abs_tol=abs_tol,rel_tol=rel_tol,identity={k:manifest[k] for k in REQUIRED_MANIFEST},
        source_trace_path=str(source.resolve()), candidate_trace_path=str(candidate.resolve()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source_jsonl',type=Path);p.add_argument('candidate_jsonl',type=Path)
    p.add_argument('--abs-tol',type=float,default=1e-7)
    p.add_argument('--rel-tol',type=float,default=1e-8)
    p.add_argument('--minimum-records',type=int,default=1)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    r=compare(a.source_jsonl,a.candidate_jsonl,abs_tol=a.abs_tol,rel_tol=a.rel_tol,minimum_records=a.minimum_records)
    body=json.dumps(r,indent=2,ensure_ascii=False)+'\n'
    print(body)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(body)
if __name__=='__main__':main()
