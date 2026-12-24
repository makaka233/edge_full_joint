"""Passive replay of recorded deployments for completed-request quantiles.

This reader never samples or selects a deployment. The optional histogram
binary must reproduce every original physical report exactly before its extra
observations are accepted. Native simulation source is not modified.
"""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from agents.deployment.distribution import Action
from training.environment import Environment, load_library
from training.rollout import advance

SCHEMA = [160,1,8,46082,-20,24,10]
HISTOGRAM_SHA = '05a4031ba8aecad0c28b41364bd80abe60852d00ebe9c76f4955203fb107dc7b'

def bounds(counts):
    cumulative = np.cumsum(counts,dtype=np.uint64)
    total = int(cumulative[-1])
    result = {}
    for name,numerator,denominator in [('p50',1,2),('p95',95,100),('p99',99,100)]:
        if not total:
            result[name] = None
            continue
        rank = (total*numerator+denominator-1)//denominator
        bucket = int(np.searchsorted(cumulative,np.uint64(rank)))
        if bucket==0:
            low,high = 0.,math.ldexp(1.,-20)
        elif bucket==SCHEMA[3]-1:
            low,high = math.ldexp(1.,25),None
        else:
            exponent,mantissa = divmod(bucket-1,1024)
            low,high = math.ldexp(1+mantissa/1024,exponent-20),math.ldexp(1+(mantissa+1)/1024,exponent-20)
        result[name] = dict(lower_s=low,upper_s=high,upper_exclusive=True,population=total,rank=rank)
    return result

class Reader:
    def __init__(self,path):
        self.path = Path(path)
        if hashlib.sha256(self.path.read_bytes()).hexdigest()!=HISTOGRAM_SHA:
            raise ValueError('histogram binary is not the independently registered artifact')
        self.dll = load_library(self.path)
        i64p,u64p = ct.POINTER(ct.c_int64),ct.POINTER(ct.c_uint64)
        self.dll.rebuild160_latency_schema.argtypes = [i64p,ct.c_size_t]
        self.dll.rebuild160_latency_read.argtypes = [ct.c_void_p,u64p,ct.c_size_t,u64p,ct.c_size_t]
        schema = np.empty(7,np.int64)
        if self.dll.rebuild160_latency_schema(schema.ctypes.data_as(i64p),7)!=0 or schema.tolist()!=SCHEMA:
            raise ValueError('unexpected histogram schema')
    def read(self,env):
        counts,metadata = np.empty((8,SCHEMA[3]),np.uint64),np.empty(10,np.uint64)
        ptr = ct.POINTER(ct.c_uint64)
        code = self.dll.rebuild160_latency_read(env.handle,counts.ctypes.data_as(ptr),counts.size,metadata.ctypes.data_as(ptr),10)
        if (code!=0 or metadata[9] or int(metadata[8])!=env.report().completed
            or not np.array_equal(counts.sum(1),metadata[:8]) or int(counts.sum())!=env.report().completed):
            raise ArithmeticError('histogram lost completed requests')
        return counts

def audit(run_folder,observer_path):
    run_folder = Path(run_folder)
    status = json.loads((run_folder/'status.json').read_text(encoding='utf8'))
    if status['state']!='completed':
        raise ValueError('replay only after the original run completes')
    config = json.loads((run_folder/'config.json').read_text(encoding='utf8'))
    output = run_folder/'latency-audit'
    output.mkdir(exist_ok=False)
    reader = Reader(observer_path)
    result = dict(binary_sha256=HISTOGRAM_SHA,schema=SCHEMA,role='recorded-action replay only',cases=[],groups={})
    totals = {}
    for seed in config['seeds']:
        for population,update,scenes in [('initial-development',0,config['development']),('final-development',config['updates'],config['development']),('test',config['updates'],config['test'])]:
            kind = 'test' if population=='test' else 'development'
            group = f'{seed}-{population}'
            totals[group] = np.zeros((8,SCHEMA[3]),np.uint64)
            result['groups'][group] = dict(episodes=0,pending=0,all_settled=True)
            for scene in scenes:
                tag = f'{seed}-{kind}-{update}-{scene}'
                source = run_folder/'trajectories'/(tag+'.steps.jsonl')
                steps = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines()]
                with Environment(reader.dll,scene,168,occupancy=True) as env:
                    previous,last = (0,0.),None
                    for period,expected in enumerate(steps):
                        if expected['period']!=period:
                            raise ValueError('recorded trajectory is not complete from cold start')
                        if period<168:
                            matrix = np.unpackbits(np.frombuffer(bytes.fromhex(expected['packed']),np.uint8)).reshape(22,32)
                            last = Action(matrix,expected['lp'])
                        actual = advance(env,last,period,previous)
                        for field in ('report','risk','fingerprint','cpu','links'):
                            if actual[field]!=expected[field]:
                                raise ArithmeticError(f'passive observer changed {tag} period {period}: {field}')
                        previous = env.report().arrived,env.risk()['area']
                    if not (env.report().done or env.risk()['reason']):
                        raise ValueError('original trajectory is administratively incomplete')
                    counts = reader.read(env)
                    summary = dict(tag=tag,group=group,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        physical_steps_verified=len(steps),pending=env.report().pending,settled=env.report().done,
                        completed=env.report().completed,arrivals=env.report().arrived,
                        completed_only_quantile_bounds_s=bounds(counts.sum(0)),
                        all_requests_quantile_bounds_s=bounds(counts.sum(0)) if env.report().done else None)
                np.savez_compressed(output/(tag+'.npz'),counts=counts)
                totals[group] += counts
                g = result['groups'][group]
                g['episodes'] += 1
                g['pending'] += summary['pending']
                g['all_settled'] &= summary['settled']
                result['cases'].append(summary)
                (output/'progress.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    for group,counts in totals.items():
        g = result['groups'][group]
        g['completed_requests'] = int(counts.sum())
        g['completed_only_quantile_bounds_s'] = bounds(counts.sum(0))
        g['all_requests_quantile_bounds_s'] = bounds(counts.sum(0)) if g['all_settled'] else None
    result['interpretation'] = 'Quantiles merge all completed requests, including failures. Pending requests remain explicit; their final latency is unknown.'
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    return output
