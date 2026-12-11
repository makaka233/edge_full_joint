#!/usr/bin/env python3
"""Resource-aware exact 20rps formal acceptance; never parallelize model processes.

One native Python/C++ learner exists at a time. Work is checkpointed at real
GS boundaries; --max-new-gs is an execution-budget limit, NOT a lower traffic
rate or a shortcut that generates fake full-run evidence. Subsequent invocations
resume from the exact saved native/optimizer/RNG state. The release gate remains
BLOCKED until every formal and original-P9 event comparison passes.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys
from pathlib import Path

from ..paths import PROJECT, PACKAGE, CONFIG, NATIVE, RESULTS, TESTS, FIXTURES
ROOT=PROJECT
CHECKPOINT_RE=re.compile(r'^gs(\d{5})$')

def best_checkpoint(base:Path,seed:int,limit:int):
    root=base/f'seed{seed}_checkpoints'
    matches=[]
    if root.exists():
        for path in root.iterdir():
            match=CHECKPOINT_RE.fullmatch(path.name)
            if match and int(match.group(1))<=limit and (path/'physical.bin').is_file() and (path/'manifest.json').is_file():
                matches.append((int(match.group(1)),path))
    return max(matches,default=(0,None))

def run_logged(command: list[str],log: Path,environment: dict[str,str]):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf8') as fd:
        fd.write('# command: '+' '.join(command)+'\n');fd.flush()
        proc=subprocess.run(command,cwd=ROOT,env=environment,stdout=fd,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f'Exited {proc.returncode}: {" ".join(command)}; full evidence in {log}')

def record(prefix,seed,target):
    return dict(seed=seed,plan_periods=target,source='actual 20 requests/sec',
        existing_checkpoint=prefix,not_a_convergence_certificate=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-gs',type=int,default=8,help='Checkpointed work unit (GS), no physical approximation')
    parser.add_argument('--max-new-gs',type=int,default=0,help='Optional per-invocation budget; 0 means run until full verification')
    parser.add_argument('--min-memory-gib',type=float,default=3.5)
    parser.add_argument('--min-disk-gib',type=float,default=3.0)
    parser.add_argument('--output-root',type=Path,default=RESULTS/'NATIVE_7200S_ACCEPTANCE')
    parser.add_argument('--seeds',nargs='+',type=int,default=[13,14])
    parser.add_argument('--skip-precheck',action='store_true',help='For re-running integration tests only; never bypass release gate')
    parser.add_argument('--build-dir', type=Path, help='Explicit native build for all segments')
    args=parser.parse_args()
    args.output_root=args.output_root.expanduser().resolve()
    if not args.output_root.is_relative_to(RESULTS.resolve()) or args.output_root==RESULTS.resolve():
        parser.error('Acceptance output must be beneath runs/results/<EXPERIMENT_ID>')
    launcher=[sys.executable,'-B','-m','scripts.native_7200s']
    if args.build_dir:launcher+=['--build-dir',str(args.build_dir.resolve())]
    assert args.batch_gs>=1 and args.max_new_gs>=0 and set(args.seeds).issubset({13,14})
    if not args.seeds:raise SystemExit('No seeds selected')
    # The original 168/336 acceptance mode is per-seed and never mixes RNGs.
    from ..preflight_official import check
    preflight=check(args.output_root,min_memory_gib=args.min_memory_gib,min_disk_gib=args.min_disk_gib,minimum_cpu=1)
    folder=args.output_root/'acceptance';folder.mkdir(parents=True,exist_ok=True)
    (folder/'sequential_preflight.json').write_text(json.dumps(preflight,indent=2)+'\n')
    if preflight['status']!='READY':
        print(json.dumps(preflight,indent=2));return 3
    environment=os.environ.copy()
    for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        environment[v]='1'
    if not args.skip_precheck:
        run_logged(launcher+['prepare'],folder/'sequential_build.log',environment)
        run_logged(launcher+['check'],folder/'strict_unit_tests_official.log',environment)
    short=args.output_root/'formal168_seed13_14'
    long=args.output_root/'formal336_seed13_14'
    budget=args.max_new_gs if args.max_new_gs else 10**9
    receipt=[]
    for seed in args.seeds:
        for target,base,stop in ((168,short,168),(336,long,168),(336,long,336)):
            # The 336 stage at 168 has to be paused before running to 336.
            complete=(base/f'seed{seed}_summary.json').is_file()
            if complete:
                summary=json.loads((base/f'seed{seed}_summary.json').read_text())
                if (summary.get('status'),summary.get('gs'),summary.get('traffic_scale')) != ('DONE',target,1.0):
                    raise RuntimeError('Existing non-official summary; refuse to overwrite')
                receipt.append(dict(seed=seed,periods=target,checkpoint=stop,status='ALREADY_DONE'))
                continue
            prefix,cp=best_checkpoint(base,seed,stop)
            # Checkpoint gs00168 may have been pruned after resuming the long
            # trajectory. Its pre-resume SHA receipt must survive independently.
            if target==336 and stop==168 and (base/f'seed{seed}_physical168_sha256.txt').is_file():
                receipt.append(dict(seed=seed,periods=target,checkpoint=stop,status='PREFIX_SHA_RETAINED'))
                continue
            if prefix==stop:
                # If a runner was interrupted AFTER the exact terminal GS
                # checkpoint but BEFORE the factual 1.5s deadline tail, only
                # finalize that tail. Never rerun the completed 7200s GS.
                if stop==target and not (base/f'seed{seed}_summary.json').is_file():
                    if cp is None:raise RuntimeError('Terminal physical checkpoint absent')
                    command=launcher+['resume','--seeds',str(seed),'--steps',str(target),
                        '--traffic-scale','1.0','--checkpoint-every','8','--resume',str(cp),
                        '--output',str(base)]
                    run_logged(command,folder/f'formal{target}_seed{seed}_deadline_tail_recovery.log',environment)
                    if not (base/f'seed{seed}_summary.json').is_file():
                        raise RuntimeError('Exact physical deadline-tail recovery failed')
                # gs00168 in 336 must be preserved before further progress.
                if target==336 and stop==168:
                    snapshot=base/f'seed{seed}_physical168_sha256.txt'
                    if not snapshot.is_file():
                        data=(cp/'physical.bin').read_bytes()
                        snapshot.write_text(hashlib.sha256(data).hexdigest()+'\n')
                        (base/f'seed{seed}_manifest168.json').write_bytes((cp/'manifest.json').read_bytes())
                receipt.append(dict(seed=seed,periods=target,checkpoint=stop,status='CHECKPOINT_READY'))
                continue
            while prefix<stop and budget>0:
                end=min(prefix+args.batch_gs,stop,prefix+budget)
                if end<=prefix:break
                command=launcher+[('resume' if cp else 'train'),
                    '--seeds',str(seed),'--steps',str(target),
                    '--traffic-scale','1.0','--checkpoint-every','8',
                    '--stop-after',str(end),'--output',str(base)]
                if cp:command+=['--resume',str(cp)]
                logfile=folder/f'formal{target}_seed{seed}_{prefix:03d}_{end:03d}.log'
                run_logged(command,logfile,environment)
                old=prefix
                prefix,cp=best_checkpoint(base,seed,stop)
                if prefix!=end:raise RuntimeError(f'Checkpoint progress {old}->{prefix} != requested end {end}')
                budget-=end-old
                receipt.append(dict(seed=seed,plan=target,gs_start=old,gs_end=prefix,
                                    traffic_scale=1.0,status='RECORDED',log=str(logfile.relative_to(ROOT))))
            if prefix==stop and target==336 and stop==168:
                snapshot=base/f'seed{seed}_physical168_sha256.txt'
                if not snapshot.is_file():
                    snapshot.write_text(hashlib.sha256((cp/'physical.bin').read_bytes()).hexdigest()+'\n')
                    (base/f'seed{seed}_manifest168.json').write_bytes((cp/'manifest.json').read_bytes())
            if prefix<stop:
                print(f'PAUSED actual native GS {prefix}/{stop}, seed {seed}; all completed checkpoints retained')
                result=dict(status='PAUSED_RESOURCE_BUDGET',seed=seed,completed_GS=prefix,
                            planned_GS=stop,remaining_both_seeds_unverified=True,receipt=receipt)
                (folder/'sequential_progress.json').write_text(json.dumps(result,indent=2)+'\n')
                return 0
    # If only one seed selected, DO NOT claim all-seed completion.
    if set(args.seeds)=={13,14}:
        run_logged([sys.executable,'-B','-m','edge_joint.native7200.validation.verify_official',str(short),str(long)],folder/'sequential_full_prefix_verification.log',environment)
        run_logged([sys.executable,'-B','-m','edge_joint.native7200.validation.validate_official_metrics',str(short),
                    '--seeds','13','14','--steps','168','--output',str(folder/'formal168_metrics.json')],
                   folder/'sequential_formal168_validation.log',environment)
        run_logged([sys.executable,'-B','-m','edge_joint.native7200.validation.validate_official_metrics',str(long),
                    '--seeds','13','14','--steps','336','--output',str(folder/'formal336_metrics.json')],
                   folder/'sequential_formal336_validation.log',environment)
        result=dict(status='FORMAL_RUNS_COMPLETED',note='Seven original-P9 physics source event comparisons still gate final engineering publication',receipt=receipt)
    else:
        result=dict(status='PARTIAL_SEEDS',note='Other seed must finish before full-run verification',receipt=receipt)
    (folder/'sequential_progress.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    # A formal run that completes still CANNOT release if seven original source
    # physical event tapes have not passed independent strict comparison.
    if set(args.seeds)=={13,14}:
        run_logged([sys.executable,'-B','-m','edge_joint.native7200.validation.release_gate','--unit-log',
                    str(folder/'strict_unit_tests_official.log'),'--short-dir',str(short),'--long-dir',str(long),'--p9-dir',str(folder/'p9_direct_comparisons'),'--output',str(folder/'release_gate.json')],
                   folder/'sequential_release_gate.log',environment)
    return 0

if __name__=='__main__':raise SystemExit(main())
