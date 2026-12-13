"""Offline completion of the registered V2 test. No training or action repair."""
import json
from hashlib import sha256
import time
import traceback

import torch

from .environment_b import dump, table
from .environment_b_design import resources
from .environment_b_pair import S_FILE, S_SHA, require
from .urban_graph_audit import fingerprint
from .urban_graph_history import _sealed, STUDY, RECEIPT_SHA
from .urban_score_physics import _runtime
from .urban_value import (ROOT, PROJECT, SEEDS, TEST, DensityHead, city_profile, cold, digest,
                          evaluate, provenance, restore, run_group)


SEAL = '52128cbc0377ddc0889546b08078163a7c3df4b56175d0e2001d7d773287cfe6'
DRIVER = 'edge_joint/native7200/validation/prototype_city.py'


class OfflineHead(DensityHead):
    """Same solver, same dual certificate. Only the wall-clock limit differs."""
    time_limit_s = 240.

    def __init__(self, hw, out):
        super().__init__(*resources(hw))
        self.out = out
        self.n = 0

    def solve(self, z):
        self.n += 1
        key = sha256(z).hexdigest()
        print('SOLVE', self.n, key, flush=True)
        start = time.perf_counter()
        record = dict(index=self.n, latent_sha256=key)
        try:
            x = super().solve(z)
            record.update(matrix_sha256=sha256(x.matrix).hexdigest(), objective=x.objective,
                          bound=x.upper_bound, seconds=x.seconds)
            return x
        finally:
            record.update(elapsed=time.perf_counter()-start)
            dump(self.out/f'solve{self.n}.json',record)
            print('SOLVER_RECORD',record,flush=True)


def sealed_models(info, state):
    trial = ROOT/'trial'
    seal = json.loads(_sealed(ROOT/'trial_seal.json', SEAL))
    require(seal['test_gs']==0 and all(digest(trial/k)==h for k,h in seal['hashes'].items()),
            'Incomplete or changed training archive')
    original = json.loads((trial/'identity.json').read_bytes())
    require(original['physics']==info['physics'] and original['commit']==seal['commit']
            and all(original[k]==info[k] for k in ('torch','numpy','python','scipy','torch_threads')),
            'Runtime drift')
    for k,h in original['source_sha256'].items():
        if k == DRIVER:
            require(h=='f164295b238229a1fff32067be77bdddb03a669978e7ee922790fd62fdc19b89',
                    'Unknown dispatcher')
        else:
            require(info['source_sha256'][k]==h, 'Training source changed: '+k)
    frozen = {}
    for s in SEEDS:
        stats = json.loads((trial/f'update{s}.json').read_bytes())
        for v in (0,1):
            learner = restore(trial/f's{s}_v{v}.pt',state,seal['commit'],s,v)
            require(fingerprint(learner[0])==stats['model_after' if v else 'model_before'],
                    'Different checkpoint')
            frozen[s,v]=learner
    return frozen


def run(out):
    require(out.parent==ROOT.resolve(), 'Expected a fresh V2 directory')
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    torch.set_num_threads(1)
    try:
        city = city_profile()
        hw = city['hardware']
        state = cold(hw)
        lib,w,source = _runtime(json.loads(_sealed(STUDY/'receipt.json', RECEIPT_SHA)),city)
        info = provenance(source)
        info.update(planned_gs=64, trial_seal_sha256=SEAL, offline_limit_s=240,
                    recovery_sha256=digest(PROJECT/'research'/ROOT.name/'RECOVERY.md'))
        dump(out/'identity.json',info)
        frozen = sealed_models(info,state)
        head = OfflineHead(hw,out)

        def group(case,n,actions):
            require(case in TEST and n==4 and len(actions)==8,'Unregistered holdout')
            return run_group(out/str(case[2]),city,lib,w,*case,n,actions)

        rows,pairs = evaluate(out,state,head,group,frozen)
        table(out/'summary.csv',rows)
        unique = {r['request_sha256']:r['arrived'] for r in rows}
        require(head.n==12 and len(rows)==16 and len(unique)==2 and sum(r['gs'] for r in rows)==64
                and digest(S_FILE)==S_SHA and sha256(w).hexdigest()==source['scheduler']['s24']
                and digest(PROJECT/source['dll'])==source['dll_sha256']
                and all(digest(PROJECT/k)==h for k,h in info['source_sha256'].items()),
                'Changed identity or budget')
        result = dict(commit=info['commit'],status='OFFLINE_HOLDOUT_ONLY',train_gs=0,test_gs=64,
                      updates=0,mean_passes=sum(p['passes'] for p in pairs if p['mode']=='mean'),
                      scored=sum(r['arrived'] for r in rows),distinct=sum(unique.values()),
                      max_work_error=max(r['max_work_error'] for r in rows),
                      max_capacity_error=max(r['max_capacity_error'] for r in rows),
                      seconds=time.perf_counter()-start)
        dump(out/'receipt.json',dict(**result,hashes={p.relative_to(out).as_posix():digest(p)
             for p in sorted(out.rglob('*')) if p.is_file()}))
        print('RESULT',result,flush=True)
    except Exception:
        dump(out/'failure.json',dict(trace=traceback.format_exc()))
        raise
