"""Post hoc demand diagnostics, separate from the predeclared acceptance result."""
from hashlib import sha256
import numpy as np

from comparison.env_acceptance import Trial, arrivals, write
from comparison.physical import H
from comparison.environment_math import Envelope, solve, tables


def witness_layouts(folder):
    # A small, identified set of observed layouts. These are only feasibility
    # witnesses for retrospective checks. They cannot select a benchmark winner.
    def observed(seed,arm,p):
        with np.load(folder/f'normal-{seed}-{arm}.npz') as data:
            return data['layouts'][p-1]
    with np.load(folder/'initial.npz') as data:
        masks = dict(data)
    masks.update(periodic403_15=observed(126403,'periodic',15),
                 periodic403_47=observed(126403,'periodic',47),
                 adaptive402_74=observed(126402,'adaptive',74))
    np.testing.assert_array_equal(masks['periodic403_15'],observed(126403,'periodic',24))
    return masks


def capacity(records,windows,masks):
    t = tables()
    fixed = {name:Envelope(x.astype(bool),t) for name,x in masks.items()}
    checks = {}
    for arm,counts in windows.items():
        r = records[arm]
        duration = min(120.,r['physical_s']-(len(r['periods'])-1)*H)
        rates = counts/duration
        row = {}
        for name,e in fixed.items():
            rhs = np.zeros(e.eq.shape[0])
            rhs[:320] = rates.ravel()
            objective,error = solve(e.cost,e.peak,np.zeros(168),e.beq,rhs)
            row[name] = dict(min_peak=objective,max_residual=error)
        checks[arm] = dict(seconds=duration,offered_by_source_class=counts.tolist(),
                           layouts=row,any_below_one=any(s['min_peak']<1. for s in row.values()))
    return checks


def matched(lib,period,blocks,tail,masks,version,out):
    # Reset both queues for this independent, retrospective single-period
    # experiment. No action changes within the period or during settlement.
    results = {}
    rows = np.concatenate(blocks)
    origin = (period-1)*H
    rows['t'] -= origin
    stream = arrivals(rows,0)
    for name in ('staged','periodic403_15'):
        x = masks[name]
        trial = Trial(lib,'static',1,x)
        trial.step(stream,H)
        offset = len(stream)
        for j in range(6):
            classes = trial.stat()[1]
            if trial.stopped or np.all(classes[:,0]==classes[:,1]):
                break
            batch = tail[(tail['t']>=origin+H+j)&(tail['t']<origin+H+j+1)].copy()
            batch['t'] -= origin
            trial.step(arrivals(batch,offset),H+j+1)
            offset += len(batch)
        # Report raises if settlement is incomplete. Never assign a timeout.
        tag = f'replay-126403-{period}-{name}'
        record = trial.report(out,tag,version,tag,[dict(
                 original_period=period,offered_sha256=sha256(b''.join(b.tobytes() for b in blocks)).hexdigest())])
        results[name] = dict(layout_sha256=sha256(x.tobytes()).hexdigest(),
                    arrivals=record['overall']['arrivals'],mean_ms=record['overall']['mean_ms'],
                    holding=record['holding'],reward=record['reward'],status=record['status'])
    write(out/f'matched-{period}.json',dict(seed=126403,period=period,sha=version,results=results))
