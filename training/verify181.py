"""Environment regressions on complete 7200 s intervals, including save/restore."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import torch

from agents.policy180 import Actor
from training.flow181 import World, ROOT, digest
from training.flow179 import World as Original
from training.run178 import json_data


def equal(a, b):
    if set(a) != set(b):
        raise ValueError('schema mismatch')
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def verify(dll, folder, seed):
    old = ROOT.parent/'REBUILD180'/'agentd179_6f073c000eb4315d.dll'
    if old.exists():
        if digest(np.frombuffer(old.read_bytes(), dtype=np.uint8)) != (
                '307c89395f6bff83073a2c714a6b7cbca1975c0f82b0f7b2dbbc0ff6b8a3d630'):
            raise ValueError('original simulator checksum')
    else:
        from simulation.agentd175_env import build_engine
        old = build_engine(output_dir=ROOT, study179=True)
    torch.manual_seed(seed)
    policy = Actor()
    log = []
    with ExitStack() as guard:
        pool = guard.enter_context(ThreadPoolExecutor(max_workers=3))
        ref = guard.enter_context(Original(old, seed, 3))
        base = guard.enter_context(World(dll, seed, 2, 0))
        new = guard.enter_context(World(dll, seed, 2, 7))
        twin = guard.enter_context(World(dll, seed, 2, 7))
        equal(new.observe(), twin.observe())
        carry = None
        for j in range(2):
            equal(ref.observe(), base.observe())
            before = new.observe()
            if j == 1:
                path = folder/'physical.bin'
                new.save(path)
                checkpoint = guard.enter_context(World.load(dll, path))
                clone = guard.enter_context(new.fork())
                equal(checkpoint.observe(), before)
                equal(clone.observe(), before)
                equal(twin.observe(), before)
            x = policy.draw(before, 181400+j, carry)['x']
            # RAM and SSD inventories remain identical across these modes.
            envs = [ref, base, new, twin] + ([checkpoint, clone] if j else [])
            fut = [pool.submit(e.step, x) for e in envs]
            data = [f.result() for f in fut]
            if not j:
                equal(data[0], data[1])
                if ref.fingerprint() != base.fingerprint():
                    raise RuntimeError('unshifted input differs')
            else:
                # Reference keeps running. Compare only the ordinary boundary.
                for key in ('od','boundary_dwell','served','boundary_pending','interference',
                            'columns','bins','arrived','completed_stage'):
                    np.testing.assert_array_equal(data[0][key], data[1][key],err_msg=key)
                for e in envs[1:]:
                    if e.fingerprint()[3] != e.metrics()['arrived']:
                        raise RuntimeError('unexpected background or missing completion')
            for out in data[3:]:
                equal(data[2], out)
            if (ref.fingerprint()[0] != base.fingerprint()[0]
                    or len({e.fingerprint() for e in envs[2:]}) != 1
                    or data[0]['arrived'] != data[2]['arrived']
                    or new.fingerprint()[0] == base.fingerprint()[0]):
                raise RuntimeError('paired request streams')
            carry = data[2]
            log.append(dict(index=j, arrivals=carry['arrived'], pending=carry['pending'],
                            delay=carry['delay'], baseline_delay=data[0]['delay'],
                            baseline_fingerprint=ref.fingerprint(), changed=new.fingerprint()))
            print('verified', log[-1], flush=True)
        if new.metrics()['pending'] or not new.metrics()['done']:
            raise RuntimeError('natural settlement failed')
        result = dict(complete=True, seed=seed, mode=7, ordinary_boundary_match=True,
                      terminal_admission='finite', base_finite=base.metrics(),
                      saved_live_restore=True, paired_fork=True, history=log,
                      topology=new.network_digest, baseline=ref.metrics(), final=new.metrics())
        json_data(folder/'verified.json', result)
        return result
