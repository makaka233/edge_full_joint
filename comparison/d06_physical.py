"""Continuous D06 comparisons. Policies only receive a PlacementState."""
from copy import deepcopy
import ctypes as C
from dataclasses import asdict
from hashlib import sha256
import os

import numpy as np
import torch

from comparison.env_acceptance import Trial, arrivals, bind, totals
from comparison.physical import H, validate
from simulation.demand_mix import MixDemand
from simulation.reward import holding_cost, switch_cost, system_reward
from simulation.topology import PlacementState
from training.d06 import Outcome


def connect(lib):
    v,i,d = C.c_void_p,C.c_int,C.c_double
    for name,ret,args in [('review_engine',v,[v]),('review_fork',v,[v,C.c_char_p]),
            ('fast_now',d,[v]),('fast_cohort_ages',i,[v,i,v]),
            ('fast_read_layout',None,[v,v]),('fast_snapshot_state',i,[v,v,v,v])]:
        method = getattr(lib,name)
        method.restype,method.argtypes = ret,args
    return bind(lib)


class Tape:
    """Policy-independent read-only replay. Future rows are never part of obs."""
    def __init__(self,seed):
        self.seed,self.periods,self.counts,self.hashes = seed,[],[],[]
        self.source = MixDemand(seed)
        self.offset = 0
        for p in range(4):
            a = self.source.read(p*H,(p+1)*H)
            self.hashes.append(sha256(a.tobytes()).hexdigest())
            self.periods.append(arrivals(a,self.offset))
            self.offset += len(a)
            self.counts.append(self.source.counts.copy())
            self.source.advance()

    def tail(self,p):
        for k in range(p+1,len(self.periods)):
            stream = self.periods[k]
            pos = 0
            for end in range(k*H+1,(k+1)*H+1):
                cut = stream['t'].searchsorted(end)
                yield stream[pos:cut],end
                pos = cut
        model = deepcopy(self.source)
        offset = self.offset
        while True:
            end = model.clock+1
            rows = arrivals(model.read(model.clock,end),offset)
            offset += len(rows)
            yield rows,end
            if end==model.period*H:
                model.advance()


class State(Trial):
    def __init__(self,lib,handle=None):
        self.lib = lib
        self.handle = handle or lib.review_create(0,4)
        self.arm = 'D06'
        self.engine = lib.review_engine(self.handle)
        self.stopped = False

    def close(self):
        if self.handle:
            self.lib.review_delete(self.handle)
            self.handle = None

    @property
    def now(self):
        return self.lib.fast_now(self.engine)

    def read(self):
        x = np.empty((28,32),np.uint8)
        self.lib.fast_read_layout(self.engine,x.ctypes.data)
        return x

    def deploy(self,x):
        validate(x,False)
        if self.lib.review_layout(self.handle,x.ctypes.data) or not np.array_equal(x,self.read()):
            raise RuntimeError('native placement differs from action')

    def ages(self,p):
        age = np.empty((p,4))
        if self.lib.fast_cohort_ages(self.engine,p,age.ctypes.data):
            raise ArithmeticError('invalid cohort')
        return age

    def observe(self,p,history):
        if p!=len(history) or self.now!=p*H or self.stopped:
            raise ValueError('D observations require a reached boundary and closed counts')
        old = self.read() if p else np.zeros((28,32))
        c,f,w = np.empty((28,32)),np.empty((28,32)),np.empty(104)
        if self.lib.fast_snapshot_state(self.engine,c.ctypes.data,f.ctypes.data,w.ctypes.data):
            raise ArithmeticError('snapshot observation')
        tensors = [torch.tensor(x,dtype=torch.float32) for x in
                   (np.asarray(history).reshape(-1,32,10),old,c,f,w)]
        # D02 receives its historical phase. D06 never reads this field.
        a = 2*np.pi*self.now/86400
        return PlacementState(*tensors,torch.tensor([np.sin(a),np.cos(a)],dtype=torch.float32))

    def save(self,path):
        if self.lib.review_snapshot(self.handle,os.fsencode(path)):
            raise OSError('native snapshot failed')
        return sha256(path.read_bytes()).hexdigest()

    def fork(self,path):
        child = self.lib.review_fork(self.handle,os.fsencode(path))
        if not child:
            raise RuntimeError('native restore failed')
        return State(self.lib,child)

    def settle(self,tape,p):
        if self.stopped or not self.ages(p+1)[:,1].any():
            return
        for rows,end in tape.tail(p):
            self.step(rows,end)
            if self.stopped or not self.ages(p+1)[:,1].any():
                return

    def overall(self,layouts):
        stats,classes,_,_ = self.stat()
        hist = np.zeros(0,dtype=np.uint64)
        for i in range(10):
            arr = np.empty(self.lib.review_hist(self.handle,i,None),dtype=np.uint64)
            self.lib.review_hist(self.handle,i,arr.ctypes.data)
            if len(arr)>len(hist):
                hist = np.pad(hist,(0,len(arr)-len(hist)))
            hist[:len(arr)] += arr
        result = totals(classes.sum(0),hist)
        price = None
        if self.stopped:
            if abs(stats[3]-30)>1e-6 or stats[1]<=2500:
                raise ArithmeticError('severe guard')
            for k in result:
                if k.endswith(('_ms','_bin')):
                    result[k] = None
        else:
            if result['outstanding'] or len(layouts)!=4:
                raise ArithmeticError('incomplete evaluation')
            price = 0.
            for p,x in enumerate(layouts):
                n,done,delay = self.cohort(p)
                if n!=done or n<=0:
                    raise ArithmeticError('unsettled cohort')
                fee = switch_cost(layouts[p-1].astype(bool),x.astype(bool)) if p else 0.
                price += system_reward(delay/n,holding_cost(x),fee)
        return dict(**result,severe=self.stopped,peak=int(stats[2]),stop_s=self.now,
              longest_over_s=float(stats[3]),original_return=price,periods=len(layouts),
              max_capacity_error=stats[4],work_error=stats[8],time_error=stats[5],
              dispatch_hash=str(self.lib.review_hash(self.handle)))


def local_value(prior,end):
    """Only the affected part of earlier cohorts is debited here."""
    if end[:,1].any() or not np.array_equal(prior[:,0],end[:-1,0]):
        raise ValueError('unfinished or inconsistent old cohort')
    old = ((end[:-1,2]-prior[:,2]-prior[:,3])/np.maximum(1,prior[:,0])).sum()
    if old < -1e-7:
        raise ArithmeticError('negative inherited delay')
    return float(end[-1,2]/max(1,end[-1,0])),float(max(0,old))


def advance(state,x,tape,p,prior,tag,main):
    """Hold the proposed action for one GS. Preserve the pre-tail main checkpoint."""
    start = p*H
    if state.now!=start:
        raise ValueError('wrong fork time')
    state.deploy(x)
    state.step(tape.periods[p],start+H)
    edge = state.now
    terminal = state
    if main and p<3 and not state.stopped:
        snap = tag.with_suffix('.edge')
        state.save(snap)
        terminal = state.fork(snap)
        snap.unlink()
    try:
        terminal.settle(tape,p)
        stats = terminal.stat()[0]
        delay,carry,value = None,None,None
        failure = None
        if terminal.stopped:
            if abs(stats[3]-30)>1e-6 or stats[1]<=2500:
                raise ArithmeticError('incorrect stopping time')
            failure = terminal.save(tag.with_suffix('.chk'))
        else:
            delay,carry = local_value(prior,terminal.ages(p+1))
            value = float(system_reward(delay+carry,holding_cost(x)))
        outcome = Outcome(terminal.now-start,value)
        return dict(**asdict(outcome),mean_ms=None if delay is None else 1000*delay,
                    carry_s=carry,peak=int(stats[2]),live=int(stats[1]),tail_s=terminal.now-edge,
                    severe=terminal.stopped,failure_sha=failure,replicas=int(x.sum()),
                    matrix_sha=sha256(x.tobytes()).hexdigest())
    finally:
        if terminal is not state:
            terminal.close()
        if not main:
            state.close()
