"""Frozen-model physical checkpoints referencing, not duplicating, source weights."""
import pickle
import cloudpickle
from edge_joint import physical_checkpoint as physical,runtime as core
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.checkpoint_io import atomic


def references(L):
    return dict(L=L,D=L.d,S=L.s,T=L.t,V=L.gate)


def save(path,state,protocol,L):
    state['identity']=core.fp(protocol);state['rng']=random_state();state['fingerprint']=physical.identity(state)
    refs=references(L);ids={id(v):k for k,v in refs.items()}
    class Pickler(cloudpickle.CloudPickler):
        def persistent_id(self,obj):
            key=ids.get(id(obj))
            return ('frozen-source',key) if key else None
    atomic(path,lambda f:Pickler(f,protocol=5).dump(state))


def load(path,protocol,L):
    refs=references(L)
    class Unpickler(pickle.Unpickler):
        def persistent_load(self,pid):
            namespace,key=pid
            if namespace!='frozen-source' or key not in refs:raise pickle.UnpicklingError('Unknown source reference')
            return refs[key]
    with path.open('rb') as f:state=Unpickler(f).load()
    assert state['identity']==core.fp(protocol)
    restore_random(state['rng']);assert physical.identity(state)==state['fingerprint']
    return state
