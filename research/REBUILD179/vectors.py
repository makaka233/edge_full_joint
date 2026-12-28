"""Reconstruct REBUILD179 vectors without sampling, simulating or saving models.

Run python -B -m research.REBUILD179.vectors from the project root. Optional
--part 0 and --part 1 split the work between two independent single-thread
processes. Finish that mode with --summary to validate the combined manifest.
Re-running a part checks its per-batch source and output hashes before reuse.
"""
import argparse
import math
import os
from time import monotonic

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
import torch

from training.learn179 import Trial, path_kl, vector
from training.run179 import ROOT, ORDER, clock, digest, read, read_tracks, restore, revision, same, write


OUT = ROOT/'vectors'
CODE = ('agents/policy179.py','agents/reach178.py','agents/credit179.py',
        'training/learn179.py','training/run179.py')
FIELDS = ('stop','stage','site')


@torch.no_grad()
def laws(net, est, row):
    """Both laws use the old realized z, old prefixes and old physical state."""
    values = dict(old_mu=[],new_mu=[],old_logz=[],new_logz=[],z=[],active=[],
                  actions=[],old_logp=[],new_logp=[],baseline=[],free=[],target=[])
    for name in FIELDS:
        for side in ('old','new'):
            values[f'{side}_{name}'] = []
    lengths = []
    parts = np.zeros(4)
    worst = 0.
    for rec in est.records:
        a, old = rec['action'], rec['old']
        new = net.replay(rec['s'],rec['prev'],a,cache=rec['cache'])
        parts += path_kl(old,new,est.temp,float(net.temp))
        k = len(a['actions'])-1
        lengths.append(k)
        ix = torch.arange(k)
        i, j = new['actions'][:-1]//32, new['actions'][:-1]%32
        lp = torch.cat((old['stop'][:-1,0]+old['stage'][ix,i]+old['site'][ix,j],
                        old['stop'][-1:,1]))
        sigma = net.temp.new_tensor(.45*est.temp)
        z = new['z']
        logz = -.5*((z-old['mu'])/sigma).square().sum()-len(z)*torch.log(sigma*math.sqrt(2*math.pi))
        worst = max(worst,abs(float(logz)-float(a['logz'])),float(np.max(abs(lp.numpy()-a['logp']))))
        for key,x in dict(old_mu=old['mu'],new_mu=new['mu'],old_logz=logz,new_logz=new['logz'],
                z=z,active=new['active'],actions=new['actions'],old_logp=lp,new_logp=new['logp'],
                baseline=rec['baseline'],free=rec['free'],target=rec['target'].sum()).items():
            values[key].append(x.numpy())
        for name in FIELDS:
            values['old_'+name].append(old[name].numpy())
            values['new_'+name].append(new[name].numpy())
    parts /= len(lengths)
    same(parts.tolist(),row['kl_parts'],'recomputed KL terms')
    same(float(parts.sum()),row['kl'],'recomputed KL sum')
    if not math.isfinite(worst) or worst>1.e-7:
        raise ArithmeticError('stored path probability mismatch')
    stack = ('old_mu','new_mu','old_logz','new_logz','z','active','target')
    packed = {key:(np.stack(v) if key in stack else np.concatenate(v)) for key,v in values.items()}
    packed.update(length=np.asarray(lengths),kl_parts=parts)
    return packed,worst


def signature(folder, unit, step):
    return dict(unit=unit,step=step,before=digest(folder/f'step_{step-1:04}.pt'),
                after=digest(folder/f'step_{step:04}.pt'),episode=digest(folder/f'episode_{step:04}.npz'),
                row=digest(folder/f'row_{step:04}.json'),script=digest(__file__))


def batch(unit, step, trial, sha, summary_only):
    folder, output = ROOT/unit, OUT/unit
    marker = output/f'step_{step:04}.json'
    archive = output/f'step_{step:04}.npz'
    start = monotonic()
    key = signature(folder,unit,step)
    if marker.is_file() and archive.is_file():
        saved = read(marker)
        if saved['key']==key and saved['sha256']==digest(archive) and saved['verified']:
            return saved
    if summary_only:
        raise RuntimeError('missing or stale evidence '+str(archive))
    row = read(folder/f'row_{step:04}.json')
    restore(trial,folder,f'step_{step-1:04}.pt')
    if (trial.step!=step-1 or row['step']!=step or row['seed']!=trial.seed or
            row['group']!=trial.group or row['checkpoint']!=f'step_{step:04}.pt' or
            row['trace']!=f'episode_{step:04}.npz'):
        raise RuntimeError('inconsistent archive')
    tracks = read_tracks(folder/row['trace'])
    estimate = trial.estimate(tracks)
    update = trial.update_actor(estimate)
    for label,value in {**estimate.stats,**update}.items():
        same(value,row[label],label)
    after = torch.load(folder/row['checkpoint'],map_location='cpu',weights_only=False)['trial']
    same(trial.net.state_dict(),after['net'],'actor including temperature')
    same(trial.step,after['step'],'step')
    dx = vector(trial.net)-estimate.theta
    exact = torch.cat([after['net'][n].reshape(-1).double() for n,_ in trial.net.named_parameters()])
    same(dx,exact-estimate.theta,'parameter displacement')
    same(float(dx.norm()),row['displacement'],'displacement norm')
    packed,worst = laws(trial.net,estimate,row)
    packed.update(g=estimate.g.numpy(),dx=dx.numpy(),old_temperature=estimate.temp,
                  temperature=float(trial.net.temp),old_sigma=.45*estimate.temp,
                  sigma=float(trial.net.sigma),unit=unit,step=step,source=row['version'])
    tmp = archive.with_suffix('.npz.new')
    with tmp.open('wb') as file:
        np.savez(file,**packed)
    os.replace(tmp,archive)
    stats = dict(key=key,verified=True,sha256=digest(archive),bytes=archive.stat().st_size,
                 version=row['version'],replay_head=sha,completed=clock(),seconds=monotonic()-start,
                 replay=max(worst,estimate.stats['replay']),paths=len(estimate.records),
                 norm=row['norm'],displacement=row['displacement'],kl=row['kl'],
                 old_temperature=row['old_temperature'],temperature=row['temperature'])
    write(marker,stats)
    return stats


def unit_evidence(unit, sha, summary_only):
    folder = ROOT/unit
    run = read(folder/'run.json')
    key = run['key']
    if (key['threads']!=1 or key['torch']!=str(torch.__version__) or
            key['group']!=unit[0] or read(folder/'latest.json')['step']!=96):
        raise RuntimeError('incompatible or incomplete historical unit '+unit)
    for name in CODE:
        if digest(name)!=key['source'][name]:
            raise RuntimeError('changed replay code '+name)
    trial = Trial(key['seed'],key['group'])
    rows = []
    (OUT/unit).mkdir(exist_ok=True)
    start = monotonic()
    for step in range(1,97):
        try:
            rows.append(batch(unit,step,trial,sha,summary_only))
        except Exception as e:
            raise RuntimeError(f'vector mismatch {unit} batch {step}') from e
        if step%16==0 and not summary_only:
            print(clock(),unit,step,round(monotonic()-start,2),flush=True)
    layout = [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),size=p.numel())
              for n,p in trial.net.named_parameters()]
    report = dict(unit=unit,seed=key['seed'],training_sha=run['commit'],batches=len(rows),
                  all_verified=all(r['verified'] for r in rows),parameters=layout,
                  paths=sum(r['paths'] for r in rows),replay_max=max(r['replay'] for r in rows),
                  bytes=sum(r['bytes'] for r in rows),seconds=sum(r['seconds'] for r in rows),
                  batches_evidence=rows)
    if report['paths']!=1440 or not report['all_verified']:
        raise RuntimeError('incomplete unit '+unit)
    write(OUT/unit/'summary.json',report)
    return {k:v for k,v in report.items() if k not in ('parameters','batches_evidence')}


def main():
    flags = argparse.ArgumentParser()
    mode = flags.add_mutually_exclusive_group()
    mode.add_argument('--part',type=int,choices=(0,1))
    mode.add_argument('--summary',action='store_true')
    args = flags.parse_args()
    start,utc,sha = monotonic(),clock(),revision()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    names = ORDER if args.part is None else ORDER[args.part::2]
    entries = [unit_evidence(name,sha,args.summary) for name in names]
    result = dict(units=entries,batches=sum(r['batches'] for r in entries),
        paths=sum(r['paths'] for r in entries),bytes=sum(r['bytes'] for r in entries),
        verified=all(r['all_verified'] for r in entries),replay_max=max(r['replay_max'] for r in entries),
        replay_head=sha,torch=str(torch.__version__),threads=1,script_sha256=digest(__file__),
        sources={k:digest(k) for k in CODE},start=utc,end=clock(),seconds_this_run=monotonic()-start,
        total_batch_seconds=sum(r['seconds'] for r in entries),summary_only=args.summary,
        definitions=[
          'g is the raw cost gradient before Fisher, dx the exact post-minus-pre parameter vector.',
          'Flattened parameter order in each unit summary follows named_parameters. Temperature is separate.',
          'Both policies evaluated on archived states, actions and z. No simulation or model save.',
          'Path order is lane-major then period. length gives K excluding STOP.',
          'stop, actions and logp lengths K+1. stage and site lengths K; site conditions on realized stage.',
          'stop, stage and site store normalized log probabilities, -inf for excluded choices.',
          'Baseline and free lengths 3K+2 in Gaussian, STOP, stage, site order.',
          'z, mu, active and logz retain all 23 coordinates or the joint density; active gates scores only.',
          'All archived update fields, actor tensors, temperature, displacement and KL terms checked exactly.'])
    if args.summary:
        result['parts'] = [read(OUT/f'part_{i}.json') for i in (0,1) if (OUT/f'part_{i}.json').exists()]
    name = 'summary.json' if args.part is None else f'part_{args.part}.json'
    write(OUT/name,result)
    print(clock(),name,result['batches'],result['verified'],result['replay_max'],flush=True)


if __name__=='__main__':
    main()
