"""Bounded Windows runtime diagnostics on the real native engine (no policy changes)."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch

from training import trainer as run
from simulation.environment import LIB, Runner, NATIVE_LIBRARY_PATH
from simulation.native.paths import RESULTS, PROJECT
from training.checkpoint import digest

clock = time.perf_counter


def fingerprint(rows):
    data = np.array([(r['arrival'],r['id'],r['user'],r['access'],r['service']) for r in rows],
                    dtype=[('t','<f8'),('id','<i4'),('uid','<i8'),('ap','<i4'),('s','<i4')])
    return hashlib.sha256(data.tobytes()).hexdigest()


def start_profile(r):
    if hasattr(LIB, 'fast_profile_start'):
        LIB.fast_profile_start.argtypes = [C.c_void_p]
        LIB.fast_profile_start.restype = None
        LIB.fast_profile_start(r.handle)


def profile(r):
    if not hasattr(LIB, 'fast_profile_read'):
        return {}
    values = (C.c_uint64*4)()
    LIB.fast_profile_read.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
    LIB.fast_profile_read.restype = None
    LIB.fast_profile_read(r.handle, values)
    result = dict(pick_s=values[0]*1e-9, inference_s=values[1]*1e-9,
                  network_calls=values[2], dispatch_hash64=hex(values[3]))
    if hasattr(LIB, 'fast_profile_features'):
        parts = (C.c_uint64*7)()
        LIB.fast_profile_features.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        LIB.fast_profile_features.restype = None
        LIB.fast_profile_features(r.handle, parts)
        fields = ('snapshot_s','heuristic_s','links_s','nonfinal_s','final_s')
        result.update({k:parts[i]*1e-9 for i,k in enumerate(fields)})
        result.update(nonfinal_count=parts[5],final_count=parts[6])
        result['dispatch_rest_s'] = (values[0]-values[1]-sum(parts[:5]))*1e-9
    return result


def breakdown(row):
    if 'pick_s' in row:
        row['physical_events_s'] = row['advance_s'] - row['pick_s']
        row['other_dispatch_s'] = row['pick_s'] - row['inference_s']
        assert row['physical_events_s'] >= 0 and row['other_dispatch_s'] >= 0
    row['pipeline_s'] = row['generate_s'] + row['inject_s'] + row['advance_s']
    return row


def short(seed, folder):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    demand = run.FormalDemand(run.make_plan(seed),seed)
    rng = np.random.default_rng(seed+9202)
    s = run.StrictS(seed)
    d = run.StrictP8(seed)
    with torch.no_grad():
        x = d.d(run.placement_features(np.zeros((28,32),bool),demand))
        layout = run.decode_scores_original(x.numpy())
    engine = Runner()
    try:
        engine.set_layout(layout)
        engine.set_native_s24(s.online, epsilon=.25, seed=seed+711, resource_q_prior=True)
        engine.set_stage_work_rates(demand.node_demand(0,7200).sum(0)[run.STAGE_SERVICE]*run.WORK)
        engine.set_training_clock(s.version,0)
        start_profile(engine)
        tic = clock()
        requests = demand.arrivals(0.,300.,rng)
        rows = [dict(arrival=r.time,id=i,user=r.user,access=r.access,service=r.service)
                for i,r in enumerate(requests)]
        t1 = clock()
        engine.arrivals(rows)
        t2 = clock()
        engine.advance(300.)
        t3 = clock()
        assert engine.verify()['code']==0
        engine.save_physical(folder/'physical.bin')
        return breakdown(dict(seed=seed, seconds=300, generate_s=t1-tic,inject_s=t2-t1,advance_s=t3-t2,
            requests=len(rows),traffic=fingerprint(rows),rng=rng.bit_generator.state,
            physical_sha256=digest(folder/'physical.bin'),stats=engine.statistics(),
            account=engine.macro(0), **profile(engine)))
    finally:
        engine.close()


def full(folder, steps=1):
    # Instrument the established training routine, including terminal accounting.
    timing = {}
    traffic = []
    boundaries = []
    def wrap(fn, name):
        def measured(*args, **kwargs):
            t = clock()
            result = fn(*args, **kwargs)
            elapsed = clock()-t
            timing[name] = timing.get(name,0.) + elapsed
            if name=='thinning_s' and args[1]>=steps*7200:
                timing['tail_generate_s']=elapsed
            if name=='inject_s':
                traffic.append(fingerprint(args[1]))
            if name=='advance_s' and args[1]%7200==0:
                boundaries.append(dict(until=args[1],advance_s=timing[name],
                                       stats=args[0].statistics(),**profile(args[0])))
            return result
        return measured
    original_init, original_close = Runner.__init__, Runner.close
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        start_profile(self)
    def close(self):
        if self.handle:
            timing.update(profile(self),stats=self.statistics())
        original_close(self)
    with patch.object(Runner,'__init__',init), patch.object(Runner,'close',close), \
         patch.object(run.FormalDemand,'arrivals',wrap(run.FormalDemand.arrivals,'thinning_s')), \
         patch.object(run,'create_rows',wrap(run.create_rows,'generate_s')), \
         patch.object(Runner,'arrivals',wrap(Runner.arrivals,'inject_s')), \
         patch.object(Runner,'advance',wrap(Runner.advance,'advance_s')), \
         patch.object(run.StrictS,'advance_macro',wrap(run.StrictS.advance_macro,'learn_s')), \
         patch.object(run,'save_cp',wrap(run.save_cp,'save_s')):
        tic=clock()
        summary=run.training(13,steps,folder)
        timing['total_s']=clock()-tic
    timing['generate_s'] += timing['tail_generate_s']
    cp=folder/f'seed13_checkpoints/gs{steps:05d}/physical.bin'
    assert len(boundaries)==steps
    return breakdown(dict(seed=13,seconds=7200*steps,traffic=traffic,boundaries=boundaries,
        physical_sha256=digest(cp),
        raw_sha256=digest(folder/'seed13_raw.csv'),requests=summary['requests'],
        rewards=summary['raw_rewards'],e2e_ms=summary['e2e_ms'],**timing))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['full','short','both'],default='both')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--steps',type=int,choices=(1,3),default=1)
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(RESULTS.resolve()) or args.repeats<1:
        parser.error('Use a new runs/results experiment path and positive repeats')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    metadata=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip(),
                  code=run.code_identity(),dll=digest(NATIVE_LIBRARY_PATH), numpy=np.__version__,
                  profile_script=digest(Path(__file__)), pid=os.getpid())
    (out/'identity.json').write_text(json.dumps(metadata,indent=2))
    with (out/'timing.jsonl').open('x') as log:
        def report(result):
            print(json.dumps(result),file=log,flush=True)
            print(json.dumps(result),flush=True)
        if args.mode!='full':
            for i in range(args.repeats):
                for seed in (13,14):
                    folder=out/f'short_{i}_{seed}'
                    folder.mkdir()
                    report(short(seed,folder))
        if args.mode!='short':
            report(full(out/'full',args.steps))


if __name__=='__main__':
    main()
