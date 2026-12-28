"""Offline REBUILD179 audit of the actual P and S histories.

Run from the project root after training:
    python -B -m research.REBUILD179.audit_credit

No simulator, deployment sampling, actor update or model save. The only
optimizer steps are in-memory reproductions of the archived critic fits.
Completed units can be reused if all source and evidence hashes match.
"""
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from agents.credit179 import RESOURCES
from training.learn179 import SCALE, Trial, finite_parameters, vector
from training.run179 import ROOT, digest, read, read_tracks, restore, same, write


UNITS = ('P1', 'P2', 'P3', 'S1', 'S2', 'S3')
FOCUS = {('P1', i) for i in (2, 12, 23, 25)} | {('S1', 87)}
STRATA = ('ordinary', 'severe', 'recovery')
KINDS = ('gaussian', 'stop', 'stage', 'site')
OUT = ROOT/'credit_audit'
SOURCES = ('training/learn179.py', 'training/run179.py', 'agents/credit179.py',
           'agents/policy179.py', 'agents/reach178.py')


def divide(a, b):
    return float(a/b) if b else None


def cosine(x, y):
    return divide(float(x@y), float(x.norm()*y.norm()))


def distribution(values):
    x = np.array([v for v in values if v is not None], dtype=np.float64)
    if not len(x):
        return dict(n=0)
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.quantile(x,.95)), minimum=float(x.min()), maximum=float(x.max()))


def frequency(values, predicate):
    x = [v for v in values if v is not None]
    count = sum(bool(predicate(v)) for v in x)
    return dict(count=count, n=len(x), fraction=divide(count,len(x)))


def calibration(totals):
    """b is the learned correction to the outside-pair baseline, y its target."""
    n = totals['n']
    if not n:
        return dict(n=0)
    y, b = totals['y']/n, totals['b']/n
    var = totals['bb']/n-b*b
    slope = (totals['yb']/n-y*b)/var if var>0 else None
    return dict(n=n, target_mean=y, correction_mean=b, bias=b-y,
                target_mae=totals['abs_y']/n, correction_abs=totals['abs_b']/n,
                residual_mae=totals['abs_e']/n, mae_ratio=divide(totals['abs_e'],totals['abs_y']),
                target_rmse=math.sqrt(totals['yy']/n), residual_rmse=math.sqrt(totals['ee']/n),
                regression_y_on_b_slope=slope, sign_flips=totals['flip'],
                nonzero_targets=n-totals['zero'], flips_over_all=totals['flip']/n,
                flips_over_nonzero=divide(totals['flip'],n-totals['zero']),
                introduced_on_zero=totals['introduced'], cancelled=totals['cancelled'])


def moments(record):
    y = float(record['target'].sum())
    length = len(record['action']['actions'])-1
    ranges = (0,1,length+2,2*length+2,3*length+2)
    out = {}
    for kind,lo,hi in zip(KINDS,ranges,ranges[1:]):
        b = record['baseline'][lo:hi][record['free'][lo:hi]]
        e = y-b
        n = len(b)
        out[kind] = Counter(n=n, y=y*n, b=float(b.sum()), yy=y*y*n,
            bb=float(b@b), yb=y*float(b.sum()), ee=float(e@e), abs_y=abs(y)*n,
            abs_b=float(b.abs().sum()), abs_e=float(e.abs().sum()),
            flip=int((e*y<0).sum()), zero=n if y==0 else 0,
            introduced=int((e!=0).sum()) if y==0 else 0,
            cancelled=int((e==0).sum()) if y!=0 else 0)
    return out


def merged(collection):
    # Counter addition drops negative sums. Use update to preserve signed moments.
    total = Counter()
    for part in collection:
        total.update(part)
    return total


def gradient_metrics(g, conditional):
    norm, corrected = float(g.norm()), float(conditional.norm())
    delta = float((conditional-g).norm())
    return dict(global_norm=norm, conditional_norm=corrected, delta_norm=delta,
                relative_change=divide(delta,norm), amplification=divide(corrected,norm),
                cosine=cosine(g,conditional), global_zero=norm==0)


def inspect_actor(estimate, tracks, initial, focus):
    # Same scores and paths as the learned baseline. Reproduce the G branch
    # of Trial.estimate exactly (score*y per path, stack, sum along 0, /4).
    # The training log's raw_full_baseline uses a separate matrix product.
    rows = estimate.records
    by_path = torch.stack([score*r['target'].sum() for r,score in zip(rows,estimate.scores)])
    g = by_path.sum(0)/4.
    metrics = gradient_metrics(g,estimate.g)
    metrics['matmul_difference'] = float((g-estimate.raw_full_baseline).norm())
    pending = [[int(r['y']['boundary_pending']) for r in tr] for tr in tracks]
    peak = max(map(max,pending))
    stratum = 'recovery' if initial>10000 else 'severe' if peak>10000 else 'ordinary'
    detail = []
    totals = {key:Counter() for key in KINDS}
    for i,r in enumerate(rows):
        stats = moments(r)
        for key,part in stats.items():
            totals[key].update(part)
        if focus:
            lane,t = divmod(i,len(tracks[0]))
            detail.append(dict(lane=lane,period=t,prior=pending[lane][t-1] if t else initial,
                boundary=pending[lane][t],target=float(r['target'].sum()),
                calibration=calibration(merged(stats.values())),
                gradient=gradient_metrics(by_path[i],estimate.per_path[i])))
    all_moments = merged(totals.values())
    if all_moments['n']!=estimate.stats['free_decisions']:
        raise AssertionError('incorrect decision partition')
    return dict(stratum=stratum, start_pending=initial, peak=peak, boundaries=pending,
                final_under_limit=sum(v[-1]<=10000 for v in pending),
                gradient=metrics, calibration=calibration(all_moments),
                moments=totals, focus_paths=detail), g


def count_huber(errors, prefix, counters):
    magnitude = errors.abs()
    counters[prefix+'_entries'] += magnitude.numel()
    counters[prefix+'_linear'] += int((magnitude>=1.).sum())
    counters[prefix+'_at_knot'] += int((magnitude==1.).sum())


@torch.no_grad()
def inspect_huber(credit, data, ids, target, physical, counters):
    # Diagnostic forward on the *same* sampled queries and pre-step parameters.
    pred = credit.components(data,ids)
    count_huber(pred.double().sum(-1)-target.double().sum(),'total',counters)
    if physical:
        scale = RESOURCES**.5
        residual = pred*scale-target.float().expand_as(pred)*scale
        count_huber(residual,'physical',counters)


def huber_summary(counts):
    return {term:dict(entries=counts[term+'_entries'], linear=counts[term+'_linear'],
                      at_knot=counts[term+'_at_knot'],
                      fraction=divide(counts[term+'_linear'],counts[term+'_entries']))
            for term in ('total','physical')}


def concat(tensors):
    return torch.cat([x.detach().reshape(-1) for x in tensors]).double()


def add_diagnostic_gradient(dest, obj, params):
    # autograd.grad does not populate .grad. Keep the original graph intact.
    grads = torch.autograd.grad(obj,params,retain_graph=True)
    with torch.no_grad():
        for dst,grad in zip(dest,grads):
            dst.add_(grad)


def replay_fits(trial, estimate, archived):
    """Mirror Trial.fit_credit's order, rounding, clipping and Adam updates.

    Diagnostic derivatives use the two terms of the same loss call. They never
    supply the optimizer gradient, even if their sum is numerically close.
    """
    params = tuple(trial.credit.parameters())
    size = len(estimate.records)
    physical = trial.group=='P'
    losses = np.zeros(2)
    evidence = []
    for iteration in range(1,5):
        trial.optimizer.zero_grad(set_to_none=True)
        total = [torch.zeros_like(p) for p in params]
        phy = [torch.zeros_like(p) for p in params]
        ids_hash, counts = sha256(), Counter()
        for r in estimate.records:
            data = r['data']
            ids = data.sample(trial.rng)
            ids_hash.update(len(ids).to_bytes(4,'little'))
            ids_hash.update(ids.numpy().tobytes())
            loss, component = trial.credit.loss(data, ids, r['target'], physical)
            losses += np.array([float(loss.detach()),float(component.detach())])/(4*size)
            inspect_huber(trial.credit,data,ids,r['target'],physical,counts)
            if physical:
                add_diagnostic_gradient(total,loss/size,params)
                add_diagnostic_gradient(phy,component/size,params)
            # Sole source of optimizer gradients. Never replace by two backwards
            # or by averaging the prefix losses across an entire batch.
            ((loss+component)/size).backward()
        actual = concat(p.grad for p in params)
        norm = nn.utils.clip_grad_norm_(trial.credit.parameters(),1.,error_if_nonfinite=True)
        clipped = concat(p.grad for p in params)
        trial.optimizer.step()
        finite_parameters(trial.credit)
        a = concat(total) if physical else actual
        b = concat(phy)
        evidence.append(dict(iteration=iteration, prefix_sha256=ids_hash.hexdigest(),
            counts=counts, huber=huber_summary(counts), preclip_norm=float(norm),
            postclip_norm=float(clipped.norm()), above_one=bool(norm>1.),
            clip_changed=not torch.equal(actual,clipped), total_norm=float(a.norm()),
            physical_norm=float(b.norm()) if physical else None,
            physical_over_total=divide(float(b.norm()),float(a.norm())) if physical else None,
            physical_total_cosine=cosine(a,b) if physical else None,
            combined_minus_parts_norm=float((actual-(a+b)).norm())))
    reproduced = dict(credit_updates=len(evidence),
        credit_queries=sum(r['counts']['total_entries'] for r in evidence),
        credit_grad_peak=max(r['preclip_norm'] for r in evidence),
        credit_total_loss=float(losses[0]), credit_physical_loss=float(losses[1]))
    for key, value in reproduced.items():
        same(value,archived[key],key)
    return evidence


def aggregate(rows):
    if not rows:
        return dict(batches=0)
    fits = [fit for row in rows for fit in row['fits']]
    by_kind = {key:merged(r['moments'][key] for r in rows) for key in KINDS}
    amplify = [r['gradient']['amplification'] for r in rows]
    angles = [r['gradient']['cosine'] for r in rows]
    phy_cos = [f['physical_total_cosine'] for f in fits]
    return dict(batches=len(rows), deployments=sum(len(r['boundaries'][0])*4 for r in rows),
        final_under_limit=sum(r['final_under_limit'] for r in rows), lanes=len(rows)*4,
        peak=max(r['peak'] for r in rows), replay_max=max(r['replay'] for r in rows),
        calibration=calibration(merged(by_kind.values())),
        by_kind={k:calibration(v) for k,v in by_kind.items()},
        batch_mae_ratio=distribution(r['calibration']['mae_ratio'] for r in rows),
        batch_flip_fraction=distribution(r['calibration']['flips_over_all'] for r in rows),
        gradients={k:distribution(r['gradient'][k] for r in rows) for k in (
            'global_norm','conditional_norm','delta_norm','relative_change','amplification',
            'cosine','matmul_difference','descent_global','descent_conditional')},
        global_zero=sum(r['gradient']['global_zero'] for r in rows),
        amplification_above={str(cut):frequency(amplify,lambda a:a>cut)
                             for cut in (1,2,5,10,50,100,1000)},
        negative_cosine=frequency(angles,lambda x:x<0),
        actual_step_uphill_global=frequency([r['gradient']['descent_global'] for r in rows],
                                           lambda x:x<0),
        fits=len(fits), huber=huber_summary(merged(f['counts'] for f in fits)),
        above_one=frequency([f['above_one'] for f in fits],bool),
        clip_changed=frequency([f['clip_changed'] for f in fits],bool),
        negative_term_cosine=frequency(phy_cos,lambda x:x<0),
        gradients_before_clip={k:distribution(f[k] for f in fits) for k in (
            'preclip_norm','total_norm','physical_norm','physical_over_total',
            'physical_total_cosine','combined_minus_parts_norm')})


def stratify(rows):
    return dict(all=aggregate(rows), **{s:aggregate([r for r in rows if r['stratum']==s])
                                      for s in STRATA})


def inspect_batch(unit, step, trial, source):
    row = read(source/f'row_{step:04}.json')
    if (row['step']!=step or trial.step!=step-1 or row['group']!=trial.group or
            row['seed']!=trial.seed or row['checkpoint']!=f'step_{step:04}.pt' or
            row['trace']!=f'episode_{step:04}.npz'):
        raise RuntimeError(f'{unit} inconsistent archived batch {step}')
    tracks = read_tracks(source/row['trace'])
    estimate = trial.estimate(tracks)
    details, g = inspect_actor(estimate,tracks,row['start_metrics']['pending'],(unit,step) in FOCUS)
    for key in ('norm','global_norm','free_decisions','baseline_abs','target_abs','residual_abs'):
        same(estimate.stats[key],row[key],key)
    same(details['peak'],row['pending_peak'],'pending_peak')
    fits = replay_fits(trial,estimate,row)
    # Never chain credit parameters from the diagnostic reproduction. Verify
    # the next snapshot and load it in full as the next batch's starting point.
    snapshot = torch.load(source/row['checkpoint'],map_location='cpu',weights_only=False)
    saved = snapshot['trial']
    for key in ('credit','optimizer','rng'):
        same(trial.state_dict()[key],saved[key],f'{unit}/{step}/{key}')
    if saved['step']!=step or saved['seed']!=trial.seed:
        raise RuntimeError('wrong checkpoint at batch end')
    trial.load_state_dict(saved)
    torch.set_rng_state(snapshot['torch_rng'])
    dx = vector(trial.net)-estimate.theta
    details['gradient'].update(descent_global=-float(g@dx),descent_conditional=-float(estimate.g@dx),
                               displacement=float(dx.norm()))
    same(details['gradient']['descent_conditional'],row['descent_dot'],'descent_dot')
    return dict(unit=unit,step=step,fits=fits,replay=estimate.stats['replay'],
                checked_next_snapshot=True,kl=row['kl'],rejected=row['rejected'],
                version=row['version'],**details)


def input_identity(unit):
    source = ROOT/unit
    run = read(source/'run.json')
    key = run['key']
    if (key['group']!=unit[0] or key['seed']!=179000+int(unit[1]) or
            read(source/'latest.json')['step']!=96 or not read(source/'stop.json')['complete']):
        raise ValueError(f'{unit} is not a complete formal history')
    if key['threads']!=1 or key['torch']!=str(torch.__version__):
        raise RuntimeError(f'{unit} PyTorch environment mismatch')
    for name in SOURCES:
        if digest(name)!=key['source'][name]:
            raise RuntimeError(f'{unit} source changed: {name}')
    # Only committed snapshots and scored episodes are inputs to this audit.
    h = sha256()
    for name in ['run.json','step_0000.pt'] + [f'{prefix}_{i:04}.{ext}'
            for i in range(1,97) for prefix,ext in (
                ('row','json'),('episode','npz'),('step','pt'))]:
        h.update(name.encode('ascii'))
        h.update(bytes.fromhex(digest(source/name)))
    return dict(unit=unit,seed=key['seed'],version=run['commit'],torch=key['torch'],
                script_sha256=digest(__file__),input_sha256=h.hexdigest())


def inspect_unit(identity):
    unit = identity['unit']
    file = OUT/f'{unit}.json'
    if file.exists():
        old = read(file)
        if (old['identity']==identity and len(old['batches'])==96 and
                all(r['checked_next_snapshot'] and r['step']==i
                    for i,r in enumerate(old['batches'],1))):
            print('verified input hashes, reusing completed unit',unit,flush=True)
            return old
    start = monotonic()
    source = ROOT/unit
    trial = Trial(identity['seed'],unit[0])
    restore(trial,source,'step_0000.pt')
    rows = []
    for step in range(1,97):
        try:
            rows.append(inspect_batch(unit,step,trial,source))
        except Exception as exc:
            raise RuntimeError(f'audit mismatch in {unit} step {step}') from exc
        if step%8==0:
            print(unit,step,'seconds',round(monotonic()-start,2),flush=True)
    result = dict(identity=identity,batches=rows,summary=stratify(rows),seconds=monotonic()-start)
    write(file,result)
    return result


def main():
    started = monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    identities = [input_identity(unit) for unit in UNITS]
    OUT.mkdir(exist_ok=True)
    results = [inspect_unit(identity) for identity in identities]
    rows = [row for obj in results for row in obj['batches']]
    focus = [r for r in rows if (r['unit'],r['step']) in FOCUS]
    if (len(rows)!=576 or len(focus)!=len(FOCUS) or
            sum(len(r['fits']) for r in rows)!=2304):
        raise RuntimeError('incomplete audit')
    summary = dict(
        identities=identities,seconds_this_invocation=monotonic()-started,
        seconds_reproduction=sum(obj['seconds'] for obj in results),
        batches=len(rows),fits=4*len(rows),scale=SCALE,focus=focus,
        by_group={g:stratify([r for r in rows if r['unit'][0]==g]) for g in ('P','S')},
        by_unit={obj['identity']['unit']:obj['summary'] for obj in results},
        definitions=[
            'Recovery means inherited pending >10000, regardless of whether the queue clears.',
            'Severe means no such inheritance and at least one scored lane boundary >10000.',
            'Ordinary means no such boundary or inheritance. Terminal counts precede settlement.',
            'Conditional and G gradients use one frozen actor and exactly the same observations.',
            'The sign is cost gradient. Descent is minus gradient dot actual archived displacement.',
            'Amplification is conditional norm / G norm, relative change is norm of difference / G norm.',
            'Undefined ratios and cosines are null. G is a control, not a ground-truth direction.',
            'Calibration weights each free random choice equally, including one Gaussian per path.',
            'Target is future physical cost minus outside-pair control, divided by scale.',
            'Prediction is the pre-fit correction. A strict sign flip excludes zero on either side.',
            'Huber linear counts include the knot. Physical counts use scaled 3024-coordinate errors.',
            'S has no physical term. Term norms aggregate the same sampled queries before clipping.',
            'Clip changed compares the actual gradient tensors before and after training clipping.',
            'Each fit uses joint backward per deployment in archive order. Component gradients are diagnostic.',
            'No actor is updated. Critic, Adam and prefix RNG match the next archived checkpoint exactly.',
            'Outcome strata and serially dependent batches provide descriptive, not causal, comparisons.'])
    write(OUT/'summary.json',summary)
    print('verified',len(rows),'batches,',summary['fits'],'fits at',OUT,flush=True)


if __name__=='__main__':
    main()
