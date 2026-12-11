#!/usr/bin/env python3
"""Replay genuine archived Python P9/V1 request traces against the frozen C++ exact kernel.

Inputs are REAL individual arrivals and outcomes from GitHub Actions artifact
V1-raw-physical-validation (run 48554894538, SHA commit 16b6e944...).
A source record's 'id' is authoritative. The JSONL file order is NOT always ID
order; treating line index as ID introduces fictitious mismatches.
This tool does not pretend to validate unarchived P9 states or learned-S states.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, os, struct, subprocess, tempfile, time
from pathlib import Path

SRC_COMMIT='16b6e944fc6ce8b528b56a1249d41adc95ff5d0c'
SOURCE_RUN=48554894538
REFERENCE_ARTIFACT=16409664166
STRUCT=struct.Struct('<di4xqii')
RECEIPT=struct.Struct('<iBd')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as file:
        for b in iter(lambda:file.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load_external_trace(folder):
    all_rows={};duplicate=0
    for file in sorted((folder/'raw_requests').glob('period-*.jsonl.gz')):
        with gzip.open(file,'rt') as fd:
            for ln in fd:
                r=json.loads(ln)
                rid=r['id']
                if rid in all_rows:
                    assert all_rows[rid] == r, (rid,'different duplicate source request')
                    duplicate+=1
                else:
                    all_rows[rid]=r
    assert all_rows and min(all_rows)==0
    # The two trailing macro cohorts only archive truly released physical
    # requests, not future/upcoming or unfinished requests. We accept a
    # comparison prefix ONLY when every original ID is present through cutoff.
    # The archive can omit late, unfinished requests (including interior IDs).
    # Verify only the comparison prefix below; never infer absent arrivals.
    return all_rows,duplicate

def replay(reference_dir,native_binary,*,arm,scenario,end,abs_tol,rel_tol,output_path):
    ref=Path(reference_dir)/scenario/arm
    source,duplicates=load_external_trace(ref)
    rows=sorted(source.values(),key=lambda r:r['id'])
    # Absolute time cutoff; before cutoff the archived prefix must be complete.
    eligible=[r for r in rows if r['arrival']<end+1.5]
    counted=[r for r in rows if r['arrival']<end]
    assert len(eligible)>1000 and len(counted)>1000
    # If missing source records occurred earlier than the selected cutoff,
    # there is no correct physical tape to replay; refuse to fill missing rows.
    prefix_ids=sorted(r['id'] for r in eligible)
    assert prefix_ids==list(range(prefix_ids[-1]+1)),('source input has incomplete prefix',len(prefix_ids),prefix_ids[-1])
    assert rows[-1]['arrival']>=end+1.5, ('cutoff too close to incomplete source tail',rows[-1]['arrival'],end)
    assert all(r['arrival']>=0 and 0<=r['service']<10 and 0<=r['access']<32 for r in eligible)
    out=Path(output_path);out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        tin=Path(folder)/'requests.bin';tout=Path(folder)/'out.bin'
        with open(tin,'wb') as f:
            for r in eligible:
                f.write(STRUCT.pack(r['arrival'],r['id'],r['user'],r['access'],r['service']))
        args=[str(native_binary),'--in',str(tin),'--out',str(tout),'--layout',('A' if arm=='A_TO_B' else arm), '--end',str(end)]
        if arm=='A_TO_B':args+=['--switch','B']
        started=time.perf_counter();p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        assert p.returncode==0,(p.returncode,p.stdout,p.stderr[-1000:])
        native_summary=json.loads(p.stdout.strip().splitlines()[-1]);wall=time.perf_counter()-started
        checked=0;max_error=0.;sum_error=0.;mismatch=[];statuses={'COMPLETED':0,'TIMED_OUT':0}
        with open(tout,'rb') as f:
            while rec:=f.read(RECEIPT.size):
                assert len(rec)==RECEIPT.size
                rid,status,finish=RECEIPT.unpack(rec)
                assert rid in source,(rid,'missing source request')
                r=source[rid]
                assert r['arrival']<end,(rid,'native returned future arrival')
                reference_status={'COMPLETED':2,'TIMED_OUT':3}[r['status']]
                if status!=reference_status:
                    mismatch.append(dict(id=rid,reason='status',native=status,source=r['status']))
                if r['finish'] is None:
                    mismatch.append(dict(id=rid,reason='missing true reference finish'))
                else:
                    e=abs(finish-float(r['finish']))
                    sum_error+=e;max_error=max(max_error,e)
                    if not math.isclose(finish,float(r['finish']),abs_tol=abs_tol,rel_tol=rel_tol):
                        mismatch.append(dict(id=rid,reason='finish',diff=e,native=finish,source=r['finish']))
                checked+=1;statuses[r['status']]+=1
        assert checked==len(counted),(checked,len(counted),'request count mismatch')
        body=dict(status='PASS' if not mismatch else 'FAIL',kind='archived_original_python_P9_V1_request_result_parity',
            source_commit=SRC_COMMIT,source_run=SOURCE_RUN,source_artifact=REFERENCE_ARTIFACT,
            native_binary_sha256=sha256(native_binary),scenario=scenario,arm=arm,
            physical_seconds_compared=end,source_input_rows=len(eligible),matched_request_records=checked,
            source_total_archived=len(rows),outcome_counts=statuses,native_summary=native_summary,
            max_completion_time_error_seconds=max_error,mean_completion_time_error_seconds=sum_error/checked,
            abs_tol=abs_tol,rel_tol=rel_tol,wall_seconds=wall,source_trace_tail_incomplete=True,
            bounded_claim='prefix-only request outcomes; not full seven-case source-P9 event/KKT trace parity',
            differences=mismatch[:20],difference_count=len(mismatch))
        out.write_text(json.dumps(body,indent=2)+'\n')
        print(json.dumps({k:body[k] for k in ['status','scenario','arm','matched_request_records','difference_count','max_completion_time_error_seconds','wall_seconds']},ensure_ascii=False))
        if mismatch:raise RuntimeError(f'P9 source/native disagreement: {len(mismatch)} requests; see {out}')
        return body

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--reference',type=Path,required=True)
    pa.add_argument('--native',type=Path,required=True)
    pa.add_argument('--scenario',choices=['normal20','gradual3'],required=True)
    pa.add_argument('--arm',choices=['A','B','A_TO_B'],required=True)
    pa.add_argument('--end',type=float,default=14398.)
    pa.add_argument('--abs-tol',type=float,default=1e-7)
    pa.add_argument('--rel-tol',type=float,default=1e-8)
    pa.add_argument('--output',type=Path,required=True)
    args=pa.parse_args()
    replay(args.reference,args.native,arm=args.arm,scenario=args.scenario,end=args.end,
            abs_tol=args.abs_tol,rel_tol=args.rel_tol,output_path=args.output)
if __name__=='__main__':main()
