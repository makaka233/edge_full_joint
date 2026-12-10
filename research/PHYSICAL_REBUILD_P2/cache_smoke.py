"""Exact no-approximation P2 reuse in 28-stage frozen macro evaluation."""
from __future__ import annotations
import json
import time
from pathlib import Path
import argparse

from edge_d.world import make_world
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner
from edge_joint.physical_rebuild.p2_exact_cache import ExactMacroCache
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout
from research.PHYSICAL_REBUILD_P2.smoke import make_tape


def new_runner(seed):
    env=make_world(seed,0,'holdout')
    sim=CancellablePeriodSimulator(env,make_legal_layout(env),pick,1,0,False,
                                   request_timeout_seconds=1.5)
    return FullPhysicalMacroRunner(sim,scheduler_identity='P2-frozen-first-host-S',
                                    environment_identity=f'P2-synthetic-world-{seed}')


def run(seed,scenario,folder):
    cache=ExactMacroCache(folder)
    arrivals=make_tape(seed,scenario)
    start=time.perf_counter()
    exact,result,first=cache.step(new_runner(seed),arrivals,
                                  external_fingerprint=f'P2-seed-{seed}-scenario-{scenario}',
                                  tape_complete=True,decision_identity='first-fixed-decision')
    miss_seconds=time.perf_counter()-start
    start=time.perf_counter()
    reuse,second,hit=cache.step(new_runner(seed),list(reversed(arrivals)),
                                  external_fingerprint=f'P2-seed-{seed}-scenario-{scenario}',
                                  tape_complete=True,decision_identity='first-fixed-decision')
    hit_seconds=time.perf_counter()-start
    ref_hash=exact.checkpoint(external_fingerprint=f'P2-seed-{seed}-scenario-{scenario}')['sha256']
    restored_hash=reuse.checkpoint(external_fingerprint=f'P2-seed-{seed}-scenario-{scenario}')['sha256']
    if not (result==second and first['mode']=='EXACT_EXECUTED' and hit['mode']=='EXACT_REPLAY' and
            ref_hash==restored_hash):
        raise AssertionError('Exact cache changed the physical and delayed reward checkpoint')
    return dict(seed=seed,scenario=scenario,requests=len(arrivals),
                miss_seconds=miss_seconds,hit_seconds=hit_seconds,
                speed_ratio=miss_seconds/hit_seconds,
                file_bytes=next(folder.glob('*.json')).stat().st_size,
                ref_hash=ref_hash,restored_hash=restored_hash,
                exact_replay_without_physical_execution=True,
                new_policy_or_traffic_generalization=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    folders=args.out.parent/'p2_exact_cache_files'
    results=[]
    for mode in ('steady','burst'):
        target=folders/mode
        target.mkdir(parents=True,exist_ok=True)
        x=run(20261210,mode,target)
        print('cache',mode,'real run',round(x['miss_seconds'],3),
              'replay',round(x['hit_seconds'],3),'speedup',round(x['speed_ratio'],2),flush=True)
        results.append(x)
    args.out.write_text(json.dumps(dict(study='P2_exact_replay',results=results),indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
