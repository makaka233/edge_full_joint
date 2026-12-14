"""One dispatch intervention per replay on an independent ENV_SPEC01 tape."""
import ctypes as C
from hashlib import sha256
import subprocess

import numpy as np

from comparison.env_acceptance import arrivals, bind, first_layouts, write
from comparison.physical import build, CHAINS
from simulation.demand import EvolvingDemand

CHOOSE = C.CFUNCTYPE(C.c_int, C.c_int, C.c_double, C.c_int, C.c_void_p, C.c_void_p)
DONE = C.CFUNCTYPE(None, C.c_int, C.c_double, C.c_int)
FIRST = {c[0] for c in CHAINS}
SEED = 126301
WINDOW = 24


def replay(out):
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lib,meta = build(out)
    bind(lib)
    lib.fast_set_callbacks.argtypes = [C.c_void_p,CHOOSE,DONE]
    lib.fast_set_callbacks.restype = None
    lib.fast_use_callback24.argtypes = [C.c_void_p,C.c_int]
    lib.fast_use_callback24.restype = None
    lib.load_aware.argtypes = CHOOSE._argtypes_
    lib.load_aware.restype = C.c_int
    layout = first_layouts(lib)['staged']
    tape = arrivals(EvolvingDemand(SEED).read(0,WINDOW+6),0)
    write(out/'manifest.json',dict(sha=sha,seed=SEED,window_s=WINDOW,
          layout_sha256=sha256(layout.tobytes()).hexdigest(),**meta))
    baseline = []
    targets = {}

    def run(intervention=None):
        observations = []
        finished = {}
        actions = []
        errors = []

        @DONE
        def finish(rid,when,cancelled):
            if cancelled:
                errors.append('cancelled')
            finished[rid] = when

        @CHOOSE
        def choose(rid,now,k,obs,mask):
            best = lib.load_aware(rid,now,k,obs,mask)
            decision = (rid,now,k,best)
            if intervention is not None:
                idx,other = intervention
                if len(actions) < idx:
                    actions.append(decision)
                elif len(actions) == idx:
                    actions.append(decision)
                    observations.append(C.string_at(obs,3072)+C.string_at(mask,32))
                    return other
                return best
            idx = len(baseline)
            baseline.append(decision)
            if now>=WINDOW:
                return best
            # The very first eligible dispatch per stage, second and question.
            # Never select a sample by its eventual outcome.
            try:
                m = bytearray(C.string_at(mask,32))
                if sum(m)<2:
                    return best
                bucket = int(now),k
                second = ('second',*bucket)
                split = ('split',*bucket)
                if second in targets and (k in FIRST or split in targets):
                    return best
                raw = C.string_at(obs,3072)
                f = np.frombuffer(raw,dtype=np.float32).reshape(32,24)
                local = next((j for j in range(32) if m[j] and f[j,6]==1.),None)
                m[best] = 0
                alternative = lib.load_aware(rid,now,k,obs,bytes(m))
                state = raw+C.string_at(mask,32)
                targets.setdefault(second,(idx,alternative,local,state))
                if k not in FIRST and local is not None:
                    other = alternative if local==best else local
                    targets.setdefault(split,(idx,other,local,state))
            except Exception as exc:
                errors.append(repr(exc))
            return best

        engine = lib.fast_create(0)
        try:
            if lib.fast_set_layout(engine,layout.ctypes.data):
                raise ValueError('invalid layout')
            lib.fast_use_callback24(engine,1)
            lib.fast_set_callbacks(engine,choose,finish)
            if lib.fast_add_arrivals(engine,tape.ctypes.data,len(tape)):
                raise ValueError('invalid input')
            end = WINDOW+6
            if intervention is not None:
                idx = intervention[0]
                rid,t,_,_ = baseline[idx]
                end = t+1.
            if lib.fast_advance(engine,end):
                raise ArithmeticError('advance failed')
            if intervention is not None:
                if actions != baseline[:idx+1] or len(observations)!=1:
                    raise AssertionError('different dispatch history')
                if rid not in finished and lib.fast_advance(engine,WINDOW+6):
                    raise ArithmeticError('continuation failed')
            if errors:
                raise ArithmeticError(errors)
            return finished, observations
        finally:
            lib.fast_destroy(engine)

    completed,_ = run()
    rows = []
    counterfactuals = {}
    for (kind,_,stage),(idx,other,local,state) in targets.items():
        rid,now,k,best = baseline[idx]
        if stage!=k or best==other or not layout[k,other]:
            raise AssertionError('not an alternative host')
        if (idx,other) not in counterfactuals:
            alt,seen = run((idx,other))
            if seen[0]!=state:
                raise AssertionError('different features or eligibility')
            counterfactuals[idx,other] = alt[rid]
        base_ms = float((completed[rid]-tape['t'][rid])*1000)
        alt_ms = float((counterfactuals[idx,other]-tape['t'][rid])*1000)
        row = dict(kind=kind,request=rid,stage=k,service=int(tape['svc'][rid]),
                   now_s=now,local=local,best=best,alternative=other,
                   baseline_ms=base_ms,alternative_ms=alt_ms,
                   observed_sha256=sha256(state).hexdigest())
        if kind=='split':
            if local not in (best,other):
                raise AssertionError('both placements are remote')
            row['remote_minus_local_ms'] = (alt_ms-base_ms if local==best else base_ms-alt_ms)
        rows.append(row)
    summary = dict(sha=sha,seed=SEED,replays=len(counterfactuals),samples=len(rows))
    for question in ('second','split'):
        values = np.array([r.get('remote_minus_local_ms',r['alternative_ms']-r['baseline_ms'])
                           for r in rows if r['kind']==question])
        summary[question] = dict(n=len(values),positive=int(sum(values>0)),
            negative=int(sum(values<0)),mean_ms=float(values.mean()),
            percentiles_ms=np.percentile(values,[5,50,95]).tolist())
    write(out/'pairs.json',rows)
    write(out/'summary.json',summary)
    print(summary,flush=True)
