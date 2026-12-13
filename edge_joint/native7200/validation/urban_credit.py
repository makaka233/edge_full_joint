"""V1. Read-only physical evidence plus analytic and autograd credit tests."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from edge_d.credit import affine_loss
from edge_d.density_head import DensityHead
from edge_d.score_calibration import StartupScale
from edge_d.urban_graph import UrbanGraphPolicy, observe
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_design import resources
from .environment_b_pair import require
from .urban_credit_archive import ARCHIVE, RECEIPT, audit
from .urban_credit_blocks import check as block_check
from .urban_credit_math import SIGMA, check as moment_check, moments, pdf
from .urban_graph_audit import fingerprint, identity
from .urban_graph_history import _sealed, load_prefix
from .urban_score_audit import digest, matrix

ROOT = RESULTS/'URBAN_D_CREDIT_V1_20261213'


def _grad(scalar, params):
    grads = torch.autograd.grad(scalar, params, retain_graph=True)
    return torch.cat([g.flatten() for g in grads]).double()


def _check_live(scores, params, scale, hw, entry, reward):
    """One original cold sample, on its own graph; never step an optimizer."""
    slope = torch.zeros_like(scores, dtype=torch.double)
    slope[0,0], slope[0,1] = 1., -1.
    rng = torch.Generator().manual_seed(entry['draw'])
    action = scale.propose(DensityHead(*resources(hw)), scores, 'B', generator=rng)
    require(sha256(action.latent.numpy()).hexdigest()==entry['scores']
            and np.array_equal(action.solution.matrix, matrix(entry['layouts']['Q'])),
            'Stochastic replay drift')
    g_a = _grad(action.score_loss(reward, 0.), params)
    g_zero = _grad(affine_loss(action, reward, 0., 0.*slope), params)
    torch.testing.assert_close(g_a, g_zero, atol=0, rtol=0)
    g_c = _grad(affine_loss(action, reward, 0., slope), params)
    diff = (action.latent-action.mean).detach()
    claimed = (reward-(slope*diff).sum())*diff/SIGMA**2+slope
    g_direct = _grad(-(action.mean*claimed).sum(), params)
    torch.testing.assert_close(g_c, g_direct, atol=2e-6, rtol=1e-5)
    require(torch.isfinite(g_c).all() and not torch.equal(g_a, g_c), 'Inactive control')
    return dict(key=entry['draw'], matrix=entry['layouts']['Q']['matrix_sha256'],
                observed_reward=reward, zero_exact=True, loss_gradient_norm_a=g_a.norm().item(),
                loss_gradient_norm_c=g_c.norm().item(),
                max_component_error=(g_direct-g_c).abs().max().item())


def _geometry(scores, params):
    # Stream 896 VJPs. Neither form nor store a dense parameter covariance.
    values = scores.flatten()
    tau = sum(_grad(x, params).square().sum().item() for x in values)
    require(np.isfinite(tau) and tau>0, 'Bad full-Jacobian norm')
    return tau


def _records(group, a, reward_gain, baseline_q, mean, tau, lam):
    q, y = [group['layouts'][i] for i in ('Q',a)]
    dx = matrix(y).astype(float)-matrix(q)
    w = dx/np.linalg.norm(dx)
    t = float((w*mean).sum()/SIGMA)
    # Fixed alternatives for a NEW two-action toy law. No fitted labels.
    # m is an oracle used only to grade the controls, never to train.
    m = reward_gain*pdf(t)
    slopes = {f:pdf(t)*(.01*(q[f+'_ms']-y[f+'_ms'])+q['holding']-y['holding'])
              for f in ('J','U')}
    slopes['reversed_J'] = -slopes['J']
    for space, norm, proj in [('latent',w.size,1.), ('parameters',tau,lam)]:
        for baseline, center in [('zero',baseline_q+reward_gain/2),('midpoint',0.)]:
            oracle = m*(norm+t*t*proj)/(norm+proj)
            for rule, c in {**slopes,'oracle':oracle}.items():
                vals = moments(t,reward_gain,center,norm,proj,c)
                require(vals['variance_a']>0 and vals['variance_c']>=0, 'Unexpected degeneracy')
                yield dict(day=group['day'], seed=group['seed'], mode=group['mode'], pair=a+'Q',
                           space=space, baseline=baseline, control=rule,
                           gain=reward_gain, t=t, m=m, tau=norm, lam=proj,
                           ratio=vals['variance_c']/vals['variance_a'], **vals)


def _stress(out):
    seals = json.loads(_sealed(ARCHIVE/'receipt.json', RECEIPT))['evidence']
    with (out/'archive_pairs.csv').open(encoding='utf8') as f:
        contrasts = {(int(r['seed']), int(r['day']), r['mode'], r['pair'][0]):r
                     for r in csv.DictReader(f) if r['pair'].endswith('Q')}
    require(len(contrasts)==32, 'Unexpected pair count')
    records, graph = [], []
    hw, hist, _ = load_prefix(23, 0)
    for seed in (13,14):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = UrbanGraphPolicy().eval()
        before = fingerprint(model)
        params = list(model.parameters())
        scores = model.scores(observe(hw, **hist))
        scale = StartupScale.fit(scores)
        mu = scores.double()-scale.offset
        mean = mu.detach().numpy()
        tau = _geometry(scores, params)
        info = dict(seed=seed, model=before, full_tau=tau, dim=mean.size,
                    parameters=sum(x.numel() for x in params), samples=[])
        for day in (23,26):
            for mode in ('mean','sample'):
                path = f'plan/s{seed}_{day}_{mode}.json'
                entry = json.loads(_sealed(ARCHIVE/path, seals[path]))
                require(before == entry['model'] and entry['offset']==scale.offset,
                        'Changed D network')
                if mode=='sample':
                    before_reward = float(contrasts[seed,day,mode,'C']['before_reward'])
                    info['samples'].append(_check_live(scores,params,scale,hw,entry,before_reward))
                else:
                    require(sha256(mean).hexdigest()==entry['scores'], 'Different mean')
                for a in 'CNJU':
                    row = contrasts[seed,day,mode,a]
                    q, y = [entry['layouts'][tag] for tag in ('Q',a)]
                    dx = matrix(y).astype(float)-matrix(q)
                    require(np.any(dx) and not dx.sum(1).any(), 'Not a position contrast')
                    w = torch.from_numpy(dx/np.linalg.norm(dx))
                    lam = _grad((mu*w).sum(),params).square().sum().item()
                    records.extend(_records(entry,a,float(row['reward_gain']),
                                            float(row['before_reward']),mean,tau,lam))
        require(before==fingerprint(model) and all(p.grad is None for p in params), 'Policy mutated')
        graph.append(info)
        print('FROZEN_D_CHECKED',seed,tau,len(info['samples']),flush=True)
    require(len(records)==512, 'Missing contrasts')
    table(out/'moments.csv', records)
    dump(out/'graph.json',graph)
    summary = []
    for space in ('latent','parameters'):
        for base in ('zero','midpoint'):
            for name in ('J','U','reversed_J','oracle'):
                group = [r for r in records if (r['space'],r['baseline'],r['control'])==(space,base,name)]
                ratio = np.array([r['ratio'] for r in group])
                summary.append(dict(space=space, baseline=base, control=name, n=len(group),
                                    reduced=int((ratio<1).sum()), increased=int((ratio>1).sum()),
                                    opposite=int(sum(r['m']*r['c']<0 for r in group)),
                                    mean_ratio=float(ratio.mean()), median_ratio=float(np.median(ratio)),
                                    min_ratio=float(ratio.min()), max_ratio=float(ratio.max()),
                                    pooled_ratio=sum(r['variance_c'] for r in group)
                                                 /sum(r['variance_a'] for r in group)))
    table(out/'summary.csv',summary)
    return graph,summary


def run(out):
    require(out.parent==ROOT.resolve(), 'Specify a fresh V1 result directory')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    info = identity()
    files = [*Path(__file__).parent.glob('urban_credit*.py'),Path(__file__).with_name('parameter_study.py'),
             PROJECT/'research'/ROOT.name/'PROTOCOL.md',Path(__file__).with_name('urban_score_audit.py')]
    files += [PROJECT/'edge_d'/f for f in ('density_head.py','credit.py','score_calibration.py')]
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix():digest(p) for p in files})
    dump(out/'identity.json', info)
    geometry = audit(out)
    dump(out/'archive.json', geometry)
    print('PHYSICAL_ARCHIVE',geometry['vs_q'],flush=True)
    dump(out/'blocks.json',block_check())
    dump(out/'control.json',moment_check())
    _stress(out)
    dump(out/'receipt.json',dict(status='VERIFIED_ZERO_GS_ONLY', source=info['commit'],
         new_physical_gs=0, optimizer_steps=0, archive_sha256=RECEIPT,
         seconds=time.perf_counter()-start, hashes={p.name:digest(p) for p in sorted(out.iterdir())}))
    print('VERIFIED_ZERO_GS_ONLY',info['commit'],flush=True)
