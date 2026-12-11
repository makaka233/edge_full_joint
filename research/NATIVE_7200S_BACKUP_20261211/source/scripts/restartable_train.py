#!/usr/bin/env python3
"""Fail-closed multi-process training for the entire 7200s/GS physical path.

Restarts only at a verified physical GS boundary. Reloads *all* physical
queue state, RNGs, D/S/T optimizers/replay and still-open arrival cohorts.
No artificial terminations, omitted requests, or surrogate Reward labels.
"""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,time,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ENGINE=ROOT/'accelerated'/'run_formal.py'


def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()


def checkpoint_at(out,seed,gs):
    folder=out/f'seed{seed}_checkpoints'/f'gs{gs:05d}'
    if not (folder/'manifest.json').is_file():raise RuntimeError('Missing atomic checkpoint: '+str(folder))
    man=json.loads((folder/'manifest.json').read_text())
    if man['next_period']!=gs or abs(man['physical_time']-7200.*gs)>1e-7:
        raise RuntimeError('Checkpoint physical GS clock mismatch')
    if man['physical_verify']['code']!=0:raise RuntimeError('Checkpoint physical conservation failed')
    for filename,sha in man['files'].items():
        if filehash(folder/filename)!=sha:raise RuntimeError('Checkpoint member integrity failure '+filename)
    return folder,man


def latest(out,seed):
    checks=sorted((out/f'seed{seed}_checkpoints').glob('gs[0-9][0-9][0-9][0-9][0-9]'))
    if not checks:return 0,None
    path=checks[-1];gs=int(path.name[2:]);checkpoint_at(out,seed,gs)
    return gs,path


def verified_result(args,seed,out):
    summary=out/f'seed{seed}_summary.json'
    if not summary.exists():raise RuntimeError('Terminal physical/reward summary missing')
    done=json.loads(summary.read_text())
    if done.get('status')!='DONE' or done.get('gs')!=args.steps:
        raise RuntimeError('Terminal physical/reward summary not DONE')
    if (done.get('arrival_mode')!=args.arrival_mode or
            done.get('advance_chunk_seconds')!=args.advance_chunk_seconds or
            done.get('traffic_scale')!=args.traffic_scale):
        raise RuntimeError('Final training identity disagrees with current request')
    ck,man=checkpoint_at(out,seed,args.steps)
    if (man['arrival_mode']!=args.arrival_mode or man['advance_chunk_seconds']!=args.advance_chunk_seconds):
        raise RuntimeError('Final checkpoint does not match registered physical process')
    if done['final_physics_verify']['code']!=0 or done['final_physical_seconds']<args.steps*7200+1.5:
        raise RuntimeError('Terminal deadline tail or resource conservation not complete')
    if not 0<=done['S_steps']<=args.steps:
        raise RuntimeError('Impossible original S optimizer update count')
    with (out/f'seed{seed}_raw.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    if [int(x['gs']) for x in rows]!=list(range(args.steps)):
        raise RuntimeError('Original Reward ledger has missing/duplicate GS')
    if any(x['reward_source']!='FULL_PHYSICAL_ARRIVAL_PERIOD' or
           int(x['arrived'])!=int(x['completed'])+int(x['timed_out']) for x in rows):
        raise RuntimeError('Censored/unsettled or fabricated reward ledger')
    return dict(seed=seed,status='DONE',gs=args.steps,arrival_mode=args.arrival_mode,
        total_requests=sum(int(x['arrived']) for x in rows),
        total_timeouts=sum(int(x['timed_out']) for x in rows),
        physical_time=done['final_physical_seconds'],
        S_updates=done['S_steps'],D_updates=done['D_steps'],T_updates=done['T_steps'],
        raw_csv_sha256=filehash(out/f'seed{seed}_raw.csv'))


def run_one(args,seed):
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    logdir=out/'segment_logs';logdir.mkdir(exist_ok=True)
    receipt=out/f'seed{seed}_segment_receipts.jsonl'
    summary=out/f'seed{seed}_summary.json'
    if summary.exists():
        data=json.loads(summary.read_text())
        if data.get('status')=='DONE' and data.get('gs')==args.steps:
            return verified_result(args,seed,out)
    n,ck=latest(out,seed)
    if n>args.steps:raise RuntimeError('Existing physical checkpoint exceeds requested horizon')
    while True:
        # Final GS checkpoint might exist after a crash before final terminal
        # tail; in that case rerun ONLY the tail, never replay the GS.
        target=min(args.steps,n+args.restart_every)
        if n==args.steps:target=n
        arguments=[sys.executable,'-u',str(ENGINE),'--seeds',str(seed),
            '--steps',str(args.steps),'--mode',args.mode,'--output',str(out),
            '--checkpoint-every',str(args.restart_every),
            '--arrival-mode',args.arrival_mode,'--advance-chunk-seconds',str(args.advance_chunk_seconds),
            '--traffic-scale',str(args.traffic_scale)]
        if target<args.steps:arguments+=['--stop-after',str(target)]
        if ck:arguments+=['--resume',str(ck)]
        logfile=logdir/f'seed{seed}_{n:05d}_to_{target:05d}.log'
        if logfile.exists():raise FileExistsError('Cannot silently overwrite existing segment log: '+str(logfile))
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONPATH=str(ROOT/'accelerated')+os.pathsep+str(ROOT)+os.pathsep+env.get('PYTHONPATH',''))
        started=time.perf_counter()
        with logfile.open('x') as stream:
            proc=subprocess.run(arguments,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                timeout=args.max_segment_seconds if args.max_segment_seconds>0 else None)
        if proc.returncode:
            raise RuntimeError(f'Seed {seed} segment {n}->{target} failed (exit {proc.returncode}); see {logfile}')
        ck,manifest=checkpoint_at(out,seed,target)
        result=dict(seed=seed,start_gs=n,end_gs=target,checkpoint_sha256=filehash(ck/'physical.bin'),
          manifest_sha256=filehash(ck/'manifest.json'),log_sha256=filehash(logfile),
          elapsed_seconds=time.perf_counter()-started,
          physical_time=manifest['physical_time'],arrival_mode=args.arrival_mode,
          advance_chunk_seconds=args.advance_chunk_seconds)
        with receipt.open('a') as f:f.write(json.dumps(result,separators=(',',':'))+'\n')
        print('SEGMENT',json.dumps({k:result[k] for k in ('seed','start_gs','end_gs','elapsed_seconds')},ensure_ascii=False),flush=True)
        if target==args.steps:
            return verified_result(args,seed,out)
        n=target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[13,14]);p.add_argument('--steps',type=int,default=168)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['variable','stable','grow','decline'],default='variable')
    p.add_argument('--arrival-mode',choices=['source-thinning','poisson-batched'],default='source-thinning')
    p.add_argument('--traffic-scale',type=float,default=1.)
    p.add_argument('--restart-every',type=int,default=2)
    p.add_argument('--advance-chunk-seconds',type=int,default=300)
    p.add_argument('--max-segment-seconds',type=int,default=0)
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or args.steps<1 or args.steps>336:
        p.error('Require unique seeds and 1<=steps<=336')
    if args.restart_every<1 or args.steps%args.restart_every:
        p.error('Restart interval must divide the total GS horizon exactly')
    if args.advance_chunk_seconds<0 or (args.advance_chunk_seconds and 7200%args.advance_chunk_seconds):
        p.error('Invalid exact subinterval')
    all_results=[run_one(args,seed) for seed in args.seeds]
    final=args.output/'restartable_training_verified.json'
    final.write_text(json.dumps(all_results,ensure_ascii=False,indent=2)+'\n')
    print('FULL_GS_DONE',json.dumps(all_results,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
