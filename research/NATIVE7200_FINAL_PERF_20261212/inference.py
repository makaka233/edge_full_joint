"""Offline DLL comparison. Reads trusted GS8 snapshots without advancing physics."""
import ctypes as C
from hashlib import sha256
import json
from statistics import median
import time

import numpy as np
import torch

from edge_joint.native7200.paths import RESULTS
from edge_joint.native7200.training_checkpoint import digest
from edge_joint.native7200.native_bridge import NATIVE_LIBRARY_PATH
from edge_joint.native7200.validation.compare_resume import checked_manifest


def compare(seed):
    cp = RESULTS/f'NATIVE7200_STABILITY_20261212/paired/{seed}a/seed{seed}_checkpoints/gs00008'
    receipt = checked_manifest(cp)
    net = torch.load(cp/'learner.pt',map_location='cpu',weights_only=False)['s']
    assert len(net.data)==32768
    keys=('encoder.0.weight','encoder.0.bias','encoder.2.weight','encoder.2.bias',
          'advantage.0.weight','advantage.0.bias','advantage.2.weight','advantage.2.bias')
    state=net.online.state_dict()
    weights=np.concatenate([state[k].numpy().reshape(-1) for k in keys])
    obs=np.stack([r['obs'] for r in net.data]).astype(np.float32,order='C')
    masks=np.stack([r['mask'] for r in net.data]).astype(np.uint8,order='C')
    args=[(o.ctypes.data,m.ctypes.data) for o,m in zip(obs,masks)]
    base=RESULTS/'NATIVE7200_DISPATCH_20261212/optimized_build/fast_exact.dll'
    assert digest(base)==receipt['code_sha256']['artifacts/fast_exact.dll']
    funcs,handles={},{}
    ptr=C.c_void_p
    for name,path in [('A',base),('B',NATIVE_LIBRARY_PATH)]:
        lib=C.CDLL(str(path))
        lib.fast_create.restype=ptr
        lib.fast_destroy.argtypes=[ptr]
        lib.fast_set_native_s24.argtypes=[ptr,ptr,C.c_int,C.c_float,C.c_uint]
        lib.fast_set_s_resource_prior.argtypes=[ptr,C.c_int]
        lib.fast_native_choose24.argtypes=[ptr,ptr,ptr]
        h=lib.fast_create(0)
        assert h and lib.fast_set_native_s24(h,weights.ctypes.data,weights.size,0.,0)==0
        lib.fast_set_s_resource_prior(h,1)
        handles[name]=(lib,h)
        funcs[name]=lib.fast_native_choose24
    times={'A':[],'B':[]}
    try:
        reference=None
        for index,name in enumerate('AB'+'ABBAABBA'):
            fn=funcs[name]
            h=handles[name][1]
            start=time.perf_counter()
            out=bytes(fn(h,x,m) for x,m in args)
            wall=time.perf_counter()-start
            if reference is None:
                reference=out
            if out!=reference:
                raise ValueError(f'Action mismatch seed {seed} position {next(i for i,(x,y) in enumerate(zip(out,reference)) if x!=y)}')
            if index>=2:
                times[name].append(wall)
        gain=1-median(times['B'])/median(times['A'])
        print(json.dumps(dict(seed=seed,checkpoint=receipt['files']['learner.pt'],
              dll=[digest(base),digest(NATIVE_LIBRARY_PATH)],decisions=len(reference),
              actions=sha256(reference).hexdigest(),times=times,reduction=gain,passed=gain>=.03)))
    finally:
        for lib,h in handles.values():
            lib.fast_destroy(h)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(1)
    for seed in (13,14):
        compare(seed)
