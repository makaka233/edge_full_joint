"""P2 safe acceleration: content-addressed replay of an EXACT full macro.

A cache hit is permitted only when the entire starting P1 checkpoint, frozen
policy identity, D/T action/matrix, full external traffic and version match.
This DOES NOT predict unseen states or generalize to changing policies.
"""
from __future__ import annotations
import json
import os
import hashlib
import inspect
import marshal
from types import ModuleType
from pathlib import Path
import numpy as np

from .macro_reference import FullPhysicalMacroRunner,arrival_tape_digest,canonical,digest

CACHE_VERSION='P2-full-physical-exact-cache-v1'


def _frozen_scheduler_fingerprint(policy):
    """Reject stateful/learned policies whose evolving action semantics are not pinned.

    For v1 cache only an ordinary closure-free Python function with immutable
    globals or recognized imported modules is accepted. Source+bytecode is
    hashed on each call; learned neural schedulers must use FULL physical mode.
    """
    if not inspect.isfunction(policy) or policy.__closure__ or policy.__dict__:
        raise RuntimeError('EXACT cache requires a stateless frozen function; learned/mutable S uses FULL')
    globals_read={}
    for name in set(policy.__code__.co_names):
        if name not in policy.__globals__:continue
        value=policy.__globals__[name]
        if isinstance(value,ModuleType):
            globals_read[name]=('module',value.__name__,str(getattr(value,'__version__','unknown')))
        elif isinstance(value,(type(None),bool,int,float,str)):
            globals_read[name]=('immutable',value)
        else:
            raise RuntimeError(f'Unverifiable mutable scheduler global: {name}')
    payload=(marshal.dumps(policy.__code__)+
             canonical(globals_read).encode('utf-8'))
    return hashlib.sha256(payload).hexdigest()


def _matrix_hash(candidate):
    if candidate is None:return None
    a=np.asarray(candidate)
    if a.dtype.kind not in 'biu' or a.ndim!=2 or not np.isin(a,(0,1)).all():
        raise ValueError('Illegal cached matrix representation')
    return hashlib.sha256(str(a.shape).encode()+a.astype('uint8').tobytes()).hexdigest()


class ExactMacroCache:
    def __init__(self,path,max_entry_bytes=40_000_000):
        self.path=Path(path)
        self.path.mkdir(parents=True,exist_ok=True)
        self.max_entry_bytes=int(max_entry_bytes)

    def _key(self,runner,arrivals,action,candidate,decision_identity,external_fingerprint):
        if runner.failed:raise RuntimeError('Cannot use a failed physical runner')
        if action not in ('KEEP','REDEPLOY','BOOTSTRAP'):
            raise ValueError('Illegal T action')
        if (action=='REDEPLOY')!=(candidate is not None):
            raise ValueError('REDEPLOY must have a matrix, KEEP must not')
        arrivals=sorted(arrivals,key=lambda a:(a.time,a.user,a.access,a.service))
        start=runner.checkpoint(external_fingerprint=external_fingerprint)
        contract=dict(version=CACHE_VERSION,start_sha256=start['sha256'],
                      actual_scheduler_code_sha256=_frozen_scheduler_fingerprint(runner.sim.scheduler),
                      scheduler_identity=runner.scheduler_identity,
                      environment_identity=runner.environment_identity,
                      external_fingerprint=external_fingerprint,
                      arrivals_sha256=arrival_tape_digest(arrivals),
                      action=action,matrix_sha256=_matrix_hash(candidate),
                      decision_identity=decision_identity)
        return digest(contract),contract,arrivals

    def step(self,runner,arrivals,*,action='KEEP',candidate=None,
             decision_identity='',external_fingerprint,tape_complete=False,
             expected_tape_sha256=None,advance_demand=False):
        if not tape_complete:raise ValueError('Cache requires a complete external arrival tape')
        if advance_demand:
            raise RuntimeError('Exact cache v1 refuses demand advance: restore future RNG state explicitly')
        key,contract,arrivals=self._key(runner,list(arrivals),action,candidate,
                                         decision_identity,external_fingerprint)
        if expected_tape_sha256 is not None and expected_tape_sha256!=contract['arrivals_sha256']:
            raise ValueError('Complete traffic tape SHA mismatch')
        path=self.path/(key+'.json')
        if path.exists():
            receipt=json.loads(path.read_text(encoding='utf-8'))
            if (receipt.get('sha256')!=digest(receipt.get('payload')) or
                    receipt['payload']['contract']!=contract or
                    receipt['payload']['version']!=CACHE_VERSION):
                raise ValueError('Corrupted/mismatched exact cache receipt')
            after=receipt['payload']['post_checkpoint']
            restored=FullPhysicalMacroRunner.from_checkpoint(
                after,runner.sim.env,runner.sim.scheduler,
                external_fingerprint=external_fingerprint,
                scheduler_identity=runner.scheduler_identity,
                environment_identity=runner.environment_identity)
            return restored,receipt['payload']['result'],dict(mode='EXACT_REPLAY',key=key)
        result=runner.step_macro(arrivals,action=action,candidate=candidate,
                     decision_identity=decision_identity,tape_complete=True,
                     expected_tape_sha256=contract['arrivals_sha256'],advance_demand=False)
        after=runner.checkpoint(external_fingerprint=external_fingerprint)
        payload=dict(version=CACHE_VERSION,contract=contract,result=result,post_checkpoint=after)
        entry=dict(payload=payload,sha256=digest(payload))
        data=canonical(entry)+'\n'
        cached=False
        if len(data.encode('utf-8'))<=self.max_entry_bytes:
            temp=path.with_suffix('.tmp')
            temp.write_text(data,encoding='utf-8')
            os.replace(temp,path)
            cached=True
        return runner,result,dict(mode='EXACT_EXECUTED',key=key,cached=cached)
