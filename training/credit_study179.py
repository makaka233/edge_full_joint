"""REBUILD179 panel E. All study fits are disjoint from every test sample.

P is the archived P actor and its pre-batch or final critic. S here denotes
a shadow critic trained on exactly that P history (not the S actor). G has
only the independent-pair baseline. Costs are minimized, gradients are raw,
and every simulation uses the full two-period suffix including settlement.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from math import sqrt
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from agents.credit179 import features
from training.flow179 import World
from training.learn179 import SCALE, Trial, assign, derivative, geometry, returns, vector
from training.run179 import (destination, digest, read, read_tracks, restore, rng,
                             rollout, same, verify_accounting, write)


LABELS = ('G', 'S', 'P')
KINDS = ('stop', 'stage', 'site')


def cosine(a, b):
    denominator = float(a.norm()*b.norm())
    return float(a@b)/denominator if denominator else None


def stats(samples, reference):
    """One observation is an independent *pair* or a full four-lane batch.

    Remove the same-sample product when estimating squared signal and
    direction agreement. Negative estimates are retained; SNR then has no
    resolved positive numerator. Half-sample directions are noisy references.
    """
    n = len(samples)
    if n < 2 or n % 2 or samples.shape != reference.shape:
        raise ValueError('expected aligned, even-size independent estimates')
    mean = samples.mean(0)
    variance = float((samples-mean).square().sum())/(n-1)
    signal = float(mean@mean) - variance/n
    cross = float(samples.sum(0)@reference.sum(0) - (samples*reference).sum())/(n*(n-1))
    a, b = samples.chunk(2)
    c, d = reference.chunk(2)
    return dict(n=n, mean_norm=float(mean.norm()), variance_trace=variance,
                mean_rms_se=sqrt(variance/n), signal_sq_unbiased=signal,
                snr=sqrt(signal/variance) if min(variance, signal)>0 else None,
                cross_dot=cross, independent_cosines=[cosine(a.mean(0), d.mean(0)),
                                                      cosine(b.mean(0), c.mean(0))])


def local_gradients(scores, labels, baselines):
    # The sibling's *current* categorical draw is independent; sharing
    # exogenous traffic and future innovations therefore keeps E[s_i Y_j]=0.
    if scores.shape[:2] != labels.shape or labels.shape[1] != 2:
        raise ValueError('expected pairs of scores and costs')
    ref = .5*(scores[:, 0]-scores[:, 1])*(labels[:, 0]-labels[:, 1])[:, None]
    estimates = {k: (scores*(labels-b)[..., None]).mean(1) for k,b in baselines.items()}
    return dict(reference=ref, **estimates)


def heldout_direction(gradients, scores, labels, severe):
    """Would the raw descent from *other* pairs favor the lower-cost arm?

    The first-order improvement in log odds is sign(Y_a-Y_b)(s_a-s_b)·g.
    Severity is a reporting stratum only, never a substitute for actual cost.
    Leave-one-out folds overlap, so these counts are descriptive.
    """
    others = (gradients.sum(0)-gradients)/(len(gradients)-1)
    margin = ((scores[:,0]-scores[:,1])*others).sum(1)
    sign = (labels[:,0]-labels[:,1]).sign()
    oriented = margin*sign
    asym = torch.as_tensor(severe[:,0]!=severe[:,1])
    result = {}
    for name,mask in [('all',sign!=0),('asymmetric_severe',asym & (sign!=0))]:
        x = oriented[mask]
        result[name] = dict(n=len(x),favor=int((x>0).sum()),oppose=int((x<0).sum()),
                            neutral=int((x==0).sum()))
    return result


class Calibration:
    """Equal mass per deployment within each free decision type."""
    def __init__(self):
        self.sums = defaultdict(lambda: np.zeros(8))

    @torch.no_grad()
    def add(self, path, data, target, critics, inherited, future):
        y = float(target.sum())
        k = len(path['actions'])-1
        masks = [torch.tensor([0])]
        for key, pos in zip(KINDS, (1,k+2,2*k+2)):
            masks.append((torch.isfinite(path[key]).sum(1)>1).nonzero().flatten()+pos)
        strata = ['all', 'severe_future' if future else 'ordinary_future']
        if inherited:
            strata.append('severe_origin')
        for name, critic in critics.items():
            b = critic.totals(data) if critic is not None else torch.zeros(len(data.query))
            for kind, ids in zip(('gaussian',)+KINDS, masks):
                if not len(ids):
                    continue
                pred = b[ids].double()
                error = pred-y
                item = np.array([1, len(ids), y, float(pred.mean()), float(error.abs().mean()),
                                 float(error.square().mean()), y*float(pred.mean()), float(pred.square().mean())])
                for stratum in strata:
                    self.sums[(stratum, kind, name)] += item

    def report(self):
        result = {}
        for (stratum,kind,name), row in sorted(self.sums.items()):
            n, count, y, b, ae, se, yb, bb = row
            spread = bb/n - (b/n)**2
            result.setdefault(stratum,{}).setdefault(kind,{})[name] = dict(
                deployments=int(n), decisions=int(count), target=y/n, prediction=b/n,
                bias=(b-y)/n, mae=ae/n, rmse=sqrt(se/n),
                slope=(yb/n-y*b/(n*n))/spread if spread>1.e-15 else None)
        return result


@torch.no_grad()
def historical_records(p, s, tracks, initial, calibration):
    _, targets = returns(tracks)
    records, maximum = [], 0.
    critics = dict(G=None, S=s.credit, P=p.credit)
    for lane, trajectory in enumerate(tracks):
        h = len(trajectory)
        pending = [initial]+[int(r['y']['boundary_pending']) for r in trajectory]
        for t, item in enumerate(trajectory):
            a = item['action']
            path = p.net.replay(item['s'], item['prev'], a)
            maximum = max(maximum, abs(float(path['logz'])-a['logz']),
                          float(np.abs(path['logp'].numpy()-a['logp']).max()))
            data = features(path, h, h-t)
            label = torch.from_numpy(targets[lane,t])
            calibration.add(path,data,label,critics,pending[t]>10000,max(pending[t+1:])>10000)
            records.append(dict(data=data,target=label))
    if not np.isfinite(maximum) or maximum>1.e-7:
        raise ArithmeticError('historical action mismatch')
    return records, float(maximum)


def fit_shadow(source, steps=96):
    """Predict before observing each batch, fit S afterwards. Never change P."""
    row = read(source/'row_0001.json')
    seed = int(row['seed'])
    p, s = Trial(seed, 'P'), Trial(seed, 'S')
    if steps == 96 or (source/'step_0000.pt').exists():
        restore(p,source,'step_0000.pt')
    same(p.credit.state_dict(),s.credit.state_dict())
    calibration, log = Calibration(), []
    for step in range(1, steps+1):
        row = read(source/f'row_{step:04}.json')
        if row['step'] != step or row['group']!='P' or row['seed']!=seed or p.step!=step-1:
            raise ValueError('expected complete P history in chronological order')
        tr = read_tracks(source/f'episode_{step:04}.npz')
        records, error = historical_records(p,s,tr,row['start_metrics']['pending'],calibration)
        fit = s.fit_credit(SimpleNamespace(records=records))
        restore(p,source,f'step_{step:04}.pt')
        if p.step!=step or p.seed!=seed or not torch.equal(s.rng.get_state(),p.rng.get_state()):
            raise RuntimeError('shadow critic sample stream diverged')
        log.append(dict(step=step,replay=error,deployments=len(records),**fit))
    return p, s.credit, dict(seed=seed,steps=steps,fit=log,prequential=calibration.report())


def free_prefix(path, kind):
    """Highest entropy free prefix of the first eligible path, before outcomes."""
    logits = path[kind].detach()
    finite = torch.isfinite(logits)
    free = finite.sum(1)>1
    if not free.any():
        return None
    entropy = -(logits.exp()*logits.masked_fill(~finite,0.)).sum(1)
    return int(entropy.masked_fill(~free,-torch.inf).argmax())


def query_index(kind, k, length):
    return dict(stop=1,stage=length+2,site=2*length+2)[kind]+k


def conditional_action(net, state, prev, origin, kind, k, value, seed):
    """Clamp exactly the observed history and sampled choice, nothing later."""
    prefix = origin['actions'][:k]
    def hook(key, idx, stage, lp, sampled):
        if idx != k:
            return None
        if key == kind:
            return value
        if key == 'stop':
            return 0
        if key == 'stage' and kind == 'site':
            return int(origin['actions'][k]//32)
        return None
    policy = dict(z=origin['z'],actions=prefix,hook=hook)
    action = net.draw(state,seed,prev,intervention=policy)
    np.testing.assert_array_equal(action['actions'][:k], prefix)
    j = int(action['actions'][k])
    actual = dict(stop=int(j==704),stage=j//32,site=j%32)[kind]
    if actual!=value or (kind=='site' and j//32 != origin['actions'][k]//32):
        raise AssertionError('conditional choice drift')
    return action


def branches(live, prepared):
    """Run arbitrary two-period branches, forking the unique parent serially."""
    initial = live.metrics()
    result = []
    with ExitStack() as stack:
        worlds = [stack.enter_context(live.fork()) for _ in prepared]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(worlds)))
        actions = [[a] for net,a,seed in prepared]
        outcomes = [[] for _ in prepared]
        fingerprints = [[] for _ in prepared]
        for t in range(2):
            jobs = []
            for j, (w,(net,_,seed)) in enumerate(zip(worlds,prepared)):
                if t:
                    actions[j].append(net.draw(w.observe(),seed,outcomes[j][0]))
                jobs.append(pool.submit(w.step,actions[j][t]['x']))
            for j,(w,job) in enumerate(zip(worlds,jobs)):
                outcomes[j].append(job.result())
                fingerprints[j].append(int(w.fingerprint()[0]))
        for w,aa,yy,fp in zip(worlds,actions,outcomes,fingerprints):
            new,error = verify_accounting(initial,w.metrics(),[dict(y=y) for y in yy])
            area = np.sum([y['dwell'] for y in yy],axis=0,dtype=np.float64)
            np.testing.assert_allclose(area.sum(),sum(y['cost'] for y in yy),rtol=3.e-8,atol=1.e-4)
            desc = dict(fp=fp,new=int(new),pending=[int(y['boundary_pending']) for y in yy],
                        cost=float(area.sum()),conservation=float(error),inherited=int(initial['pending']),
                        actions=[a['actions'].tolist() for a in aa])
            result.append((desc,area))
    if len({(tuple(r['fp']),r['new']) for r,_ in result})!=1:
        raise AssertionError('mismatched external inputs')
    return result


def summary(values):
    return dict(n=len(values),mean=float(np.mean(values)) if len(values) else None,
                se=float(np.std(values,ddof=1)/sqrt(len(values))) if len(values)>1 else None)


def local_probe(p, shadow, dll, folder, scene, kind, pairs=16):
    """Local reference for one score term at a common, pre-outcome context."""
    net = p.net
    with World(dll,scene,3) as live:
        previous = net.draw(live.observe(),rng(scene,0))
        prev = live.step(previous['x'])
        state = live.observe()
        desc = dict(scene=scene,kind=kind,origin=previous['actions'].tolist(),
                    inherited=int(prev['boundary_pending']),covered=False,periods=1)
        for attempt in range(64):
            origin = net.draw(state,rng(scene,1,attempt),prev)
            path = net.replay(state,prev,origin)
            k = free_prefix(path,kind)
            if k is not None:
                break
        else:
            return dict(desc,attempts=64)
        length = len(origin['actions'])-1
        probabilities = path[kind][k].detach().exp().numpy()
        draws = np.random.default_rng(rng(scene,2)).choice(
            len(probabilities),size=(pairs,2),p=probabilities)
        params = tuple(net.parameters())
        gradients = {v: derivative(path[kind][k,v],params,retain=True) for v in np.unique(draws)}
        data = features(path,2,2)
        q = query_index(kind,k,length)
        with torch.no_grad():
            components = dict(G=np.zeros(3024))
            baselines = dict(G=0.)
            for name,critic in [('S',shadow),('P',p.credit)]:
                components[name] = critic.components(data,torch.tensor([q]))[0].double().numpy()
                baselines[name] = float(critic.totals(data)[q])
        del path
        independent = [(net,net.draw(state,rng(scene,3,i),prev),rng(scene,4,i)) for i in range(2)]
        controls = branches(live,independent)
        offset = np.mean([area for _,area in controls],axis=0)
        evidence, labels = [], []
        for start in range(0,pairs,2):
            batch = []
            for j in range(start,min(start+2,pairs)):
                for v in draws[j]:
                    action = conditional_action(net,state,prev,origin,kind,k,int(v),rng(scene,5,j))
                    batch.append((net,action,rng(scene,6,j)))
            outcomes = branches(live,batch)
            for row,area in outcomes:
                if row['fp']!=controls[0][0]['fp'] or row['new']!=controls[0][0]['new']:
                    raise AssertionError('different branch arrivals')
                evidence.append(row)
                labels.append((area-offset)/SCALE)
    vectors = np.asarray(labels).reshape(pairs,2,-1)
    y = torch.from_numpy(vectors.sum(-1))
    scores = torch.stack([gradients[v] for v in draws.ravel()]).reshape(pairs,2,-1)
    estimates = local_gradients(scores,y,baselines)
    estimates_report = {name:stats(xs, estimates['reference']) for name,xs in estimates.items()}
    cost = np.asarray([row['cost'] for row in evidence]).reshape(pairs,2)
    diff = cost[:,0]-cost[:,1]
    distinct = draws[:,0]!=draws[:,1]
    if np.any(diff[~distinct]!=0):
        raise ArithmeticError('matched suffix changed identical branches')
    severe = np.asarray([max(row['pending'])>10000 for row in evidence]).reshape(pairs,2)
    for name,g in estimates.items():
        estimates_report[name]['heldout'] = heldout_direction(g,scores,y,severe)
    detail = {}
    for a,b in sorted({tuple(sorted(d)) for d in draws if d[0]!=d[1]}):
        sign = ((draws[:,0]==b)&(draws[:,1]==a)).astype(int)-((draws[:,0]==a)&(draws[:,1]==b))
        detail[f'{b}-{a}'] = summary((diff*sign)[sign!=0])
    calibration = {}
    for key,b in baselines.items():
        residual = y.numpy()-b
        calibration[key] = dict(prediction=b,target=float(y.mean()),mae=float(np.abs(residual).mean()),
            rmse=float(np.sqrt(np.square(residual).mean())),
            coordinate_rmse=float(np.sqrt(np.square(vectors-components[key]).mean())),
            severe_mae=float(np.abs(residual[severe]).mean()) if severe.any() else None)
    filename = f'prefix_{scene}.npz'
    ids = np.unique(draws)
    np.savez_compressed(folder/filename,draws=draws,classes=ids,
        scores=np.stack([gradients[v].numpy() for v in ids]),labels=vectors,
        offset=offset,**components)
    write(folder/f'branches_{scene}.json',dict(controls=[r for r,_ in controls],outcomes=evidence))
    desc.update(covered=True,k=k,attempts=attempt+1,anchor=origin['actions'].tolist(),
        z=origin['z'].tolist(),probabilities=probabilities.tolist(),draws=draws.tolist(),archive=filename,
        pairs=pairs,periods=1+4+4*pairs,discordant=int(distinct.sum()),severe_arms=int(severe.sum()),
        asymmetric_severe=int((severe[:,0]!=severe[:,1]).sum()),
        severe_but_cheaper=int(((severe[:,0].astype(int)-severe[:,1].astype(int))*diff<0).sum()),
        paired_s=summary(diff),absolute_s=summary(np.abs(diff)),oriented_s=detail,
        calibration=calibration,gradients=estimates_report)
    return desc


@torch.no_grad()
def matched_model(p, estimate, target=.1, tolerance=2.e-5):
    """Measure the actual chain-rule KL on identical old deployment paths.

    A diagnostic radial search, with temperature held fixed. This is not the
    training backtracking rule. A failed match is flagged, never substituted
    silently or omitted from physical scoring.
    """
    if not torch.equal(vector(p.net),estimate.theta) or float(p.net.temp)!=estimate.temp:
        raise ValueError('not the frozen actor')
    d = geometry(p.net,estimate)
    if not torch.isfinite(d).all() or float(estimate.g@d)>0:
        raise ArithmeticError('invalid diagnostic direction')
    expected = float((estimate.scores@d).square().mean())
    trial = min(1.,sqrt(2*target/(expected+1.e-16)))
    lo, hi, chosen, parts = 0., None, 0., np.zeros(4)
    try:
        for it in range(36):
            assign(p.net,estimate.theta+trial*d)
            measured = p.measure_kl(estimate)
            total = float(measured.sum())
            if total <= target:
                chosen, parts = trial, measured
                if total >= target-tolerance or total == 0.:
                    break
                lo = trial
            else:
                hi = trial
            # Local quadratic interpolation with a strict fallback bracket.
            proposal = trial*sqrt((target-.25*tolerance)/total)
            if hi is None:
                trial = min(trial*16.,proposal)
            elif lo < proposal < hi and abs(proposal-trial)>1.e-12*trial:
                trial = proposal
            else:
                trial = .5*(hi+lo)
        assign(p.net,estimate.theta+chosen*d)
        actual = vector(p.net)-estimate.theta
        dot = float(estimate.g@actual)
        if dot > 0 or not torch.isfinite(actual).all():
            raise ArithmeticError('invalid measured step')
        model = deepcopy(p.net)
        return model, dict(alpha=chosen,kl=float(parts.sum()),kl_parts=parts.tolist(),
            matched=bool(target-tolerance<=parts.sum()<=target),target=target,
            tolerance=tolerance,trials=it+1,raw_dot_displacement=dot,displacement=float(actual.norm()))
    finally:
        assign(p.net,estimate.theta)


def whole_probe(p, shadow, dll, folder, scene, calibration):
    """Two independent batches and two fresh four-way matched comparisons."""
    raw = defaultdict(list)
    updates, arrays = [], {}
    with World(dll,scene,2) as live:
        for rep in range(2):
            tracks,_,_,meta = rollout(p.net,dll,scene,rep+1,dict(
                h=2,start=0,limit=2,carrier=None),live,None)
            critics = dict(G=None,S=shadow,P=p.credit)
            _,targets = returns(tracks)
            with torch.no_grad():
                for i,track in enumerate(tracks):
                    severe = [int(r['y']['boundary_pending'])>10000 for r in track]
                    for t,item in enumerate(track):
                        a = item['action']
                        path = p.net.replay(item['s'],item['prev'],a,
                                            cache=p.net.prepare(item['s'],item['prev'],a))
                        calibration.add(path,features(path,2,2),torch.from_numpy(targets[i,t]),
                                        critics,t>0 and severe[t-1],any(severe[t:]))
            arrays[f'labels_{rep}'] = targets
            arrays[f'pending_{rep}'] = np.asarray([[int(r['y']['boundary_pending'])
                                                   for r in tr] for tr in tracks])
            arrays[f'positions_{rep}'] = np.asarray([[r['action']['x'] for r in tr] for tr in tracks])
            first,future = rng(scene,70,rep),rng(scene,80,rep)
            state = live.observe()
            prepared = [(p.net,p.net.draw(state,first),future)]
            matched = {}
            for name,critic in critics.items():
                est = p.estimate(tracks,credit=critic)
                raw[name].append(est.g)
                arrays[f'gradient_{rep}_{name}'] = est.g.numpy()
                net,info = matched_model(p,est)
                arrays[f'displacement_{rep}_{name}'] = (vector(net)-est.theta).numpy()
                prepared.append((net,net.draw(state,first),future))
                matched[name] = dict(**info,**est.stats)
            results = branches(live,prepared)
            costs = {}
            for name,(description,area) in zip(('old',)+LABELS,results):
                if description['fp']!=[int(r['fp'][0]) for r in tracks[0]]:
                    raise AssertionError('different held-out request streams')
                description.update(ms=1000*description['cost']/description['new'],
                                   delta_ms=1000*(description['cost']-results[0][0]['cost'])/description['new'])
                arrays[f'physical_{rep}_{name}'] = area
                costs[name] = description
            updates.append(dict(rep=rep,matched=matched,physical=costs,first=first,
                                future=future,input=meta))
    gradients = {key:torch.stack(items) for key,items in raw.items()}
    quality = {key:stats(items,gradients['G']) for key,items in gradients.items()}
    for i,row in enumerate(updates):
        for name in LABELS:
            d = torch.from_numpy(arrays[f'displacement_{i}_{name}'])
            row['matched'][name]['independent_dot_displacement'] = float(gradients['G'][1-i]@d)
    np.savez_compressed(folder/f'whole_{scene}.npz',**arrays)
    return dict(scene=scene,periods=32,gradients=quality,updates=updates)


def aggregate(probes):
    """Average *within-state* gradient statistics, keeping scenes distinct."""
    results = {}
    for name in LABELS:
        rows = [item['gradients'][name] for item in probes]
        if not rows:
            continue
        variance = float(np.mean([r['variance_trace'] for r in rows]))
        signal = float(np.mean([r['signal_sq_unbiased'] for r in rows]))
        cos = [v for r in rows for v in r['independent_cosines'] if v is not None]
        results[name] = dict(contexts=len(rows),variance_trace=variance,
            signal_sq_unbiased=signal,snr=sqrt(signal/variance) if min(signal,variance)>0 else None,
            cross_dot=float(np.mean([r['cross_dot'] for r in rows])),
            defined_cosines=len(cos),mean_independent_cosine=float(np.mean(cos)) if cos else None)
        if 'updates' in probes[0]:
            trials = [u for item in probes for u in item['updates']]
            total = sum(u['physical'][name]['cost'] for u in trials)
            base = sum(u['physical']['old']['cost'] for u in trials)
            count = sum(u['physical'][name]['new'] for u in trials)
            results[name].update(matched=sum(u['matched'][name]['matched'] for u in trials),
                trials=len(trials),ms=1000*total/count,base_ms=1000*base/count,
                delta_ms=1000*(total-base)/count,severe=sum(
                    max(u['physical'][name]['pending'])>10000 for u in trials))
        else:
            results[name]['heldout'] = {
                stratum:{k:sum(r['heldout'][stratum][k] for r in rows)
                         for k in ('n','favor','oppose','neutral')}
                for stratum in ('all','asymmetric_severe')}
    return results


def execute(args,dll,folder,sha):
    start = monotonic()
    source = destination(args.source)
    folder = Path(folder)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p,shadow,fit = fit_shadow(source)
    checkpoint = source/'step_0096.pt'
    write(folder/'shadow.json',fit)
    report = dict(panel='credit',sha=sha,source=args.source,source_sha=read(
        source/'row_0096.json')['version'],checkpoint_sha256=digest(checkpoint),
        engine_sha256=digest(dll),script_sha256=digest(__file__),temperature=float(p.net.temp),
        horizon=2,scale=SCALE,history='shadow.json',steps=fit['steps'],
        notes=['Shadow S and P use the same P history; G is independent-pair control only.',
               'Prefix chosen without outcomes, maximum entropy on first eligible frozen path.',
               'Reference is one local score term. Whole-policy reference uses independent G.',
               'Cross products and signal estimates may be negative from finite sampling.',
               'Held-out log odds use raw descent from other pairs, before Fisher or KL.',
               'Asymmetric severe is an outcome stratum, not an unbiased gradient condition.',
               'Horizon two extrapolates beyond the three- and nine-period training inputs.',
               'Whole update comparison holds temperature fixed. KL is empirical on old paths.',
               'New policy draws on the same arrivals test conditional, not OOD, gain.'])
    initial = (vector(p.net),vector(p.credit),vector(shadow))
    probes, whole = [], []
    for j in range(12):
        scene = 179980+j
        row = local_probe(p,shadow,dll,folder,scene,KINDS[j//4])
        write(folder/f'prefix_{scene}.json',row)
        probes.append(row)
        print('credit prefix',scene,row['kind'],row.get('discordant'),flush=True)
    calibration = Calibration()
    for scene in range(179994,180000):
        row = whole_probe(p,shadow,dll,folder,scene,calibration)
        write(folder/f'whole_{scene}.json',row)
        whole.append(row)
        print('credit full',scene,flush=True)
    same(initial,(vector(p.net),vector(p.credit),vector(shadow)))
    report.update(covered=sum(r['covered'] for r in probes),
        missing=[r['scene'] for r in probes if not r['covered']],
        severe_prefix_origins=sum(r['inherited']>10000 for r in probes),
        severe_prefix_arms=sum(r.get('severe_arms',0) for r in probes),
        asymmetric_severe_pairs=sum(r.get('asymmetric_severe',0) for r in probes),
        local={kind:aggregate([r for r in probes if r['covered'] and r['kind']==kind])
               for kind in KINDS},whole=aggregate(whole),calibration=calibration.report(),
        periods=sum(r['periods'] for r in probes+whole),seconds=monotonic()-start)
    write(folder/'summary.json',report)
    return report
