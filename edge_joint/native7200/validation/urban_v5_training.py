"""Offline V5 training figures. Each point is an independent one-window rollout."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from .environment_b import dump, table
from .environment_b_pair import require
from .urban_v3_report import _rows
from .urban_v4_report import _weighted
from .urban_v5 import DRAWS, SEEDS, TRAIN


ARMS = tuple(product(SEEDS, 'AB'))
COORDS = ('host', 'matching', 'input', 'output')


def _batch(rows, seed, policy, v, info, prior):
    label = f's{seed}_{policy}'
    require(len(rows) == 8 and info['draws'] == list(DRAWS[v]) and
            info['mode'] == ('low' if policy == 'A' else 'paired') and
            (v == 0 or info['model_before'] == prior['model_after']),
            'Incomplete batch or model discontinuity '+label)
    for i, r in enumerate(rows):
        day, slot, key = TRAIN[v][i//2]
        draw = str(DRAWS[v][i]) if policy == 'A' else f'{v}:{i//2}:{i%2}'
        require(r['arm'] == f'{label}_v{v}_d{i}' and r['mode'] == 'train' and
                tuple(int(r[k]) for k in ('seed','version','index','day','slot','demand','gs'))
                == (seed,v,i,day,slot,key,1) and r['policy'] == policy and r['draw'] == draw
                and r['model'] == info['model_before'] and r['matrix_sha256'] == r['action_sha256'],
                'Wrong training identity '+label)
        n, done, lost = (int(r[k]) for k in ('arrived','completed','timeouts'))
        reward, delay = float(r['reward']), float(r['penalized_ms'])
        require(n == done+lost and n > 0 and min(done,lost) >= 0 and
                int(r['pending_target']) == float(r['switch']) == 0 and
                abs((float(r['completed_ms'] or 0)*done+11500*lost)/n-delay) <= 1e-7 and
                reward == info['rewards'][i] and abs(reward+.01*delay+float(r['holding'])) <= 1e-7,
                'Inconsistent physical return '+r['arm'])
    shift = info['shift']
    a = policy == 'A'
    if not a:
        require(info['before'] == (prior['after'] if v else [0.]*4),
                'Readout coefficient discontinuity')
        u = np.asarray(info['probes'])
        g = np.asarray(info['rewards'])@u/8
        delta = np.subtract(info['after'], info['before'])
        require(u.shape == (8,4) and np.array_equal(u[::2],-u[1::2])
                and np.allclose(g,info['gradient'],rtol=1e-10,atol=1e-11)
                and abs(np.linalg.norm(g)-info['raw_gradient_norm']) <= 1e-10
                and abs(.5*(delta@delta)-info['latent_kl']) <= 1e-12 and info['latent_kl'] <= .5+1e-12,
                'Wrong coordinate gradient or KL')
    counts = {k:sum(int(r[k]) for r in rows) for k in ('arrived','completed','timeouts')}
    return dict(seed=seed, policy=policy, version_before=v, update=v+1, first_gs=8*v+1, last_gs=8*v+8,
                **counts, mean_reward=sum(info['rewards'])/8, min_reward=min(info['rewards']),
                weighted_completed_ms=_weighted(rows,'completed_ms','completed'),
                weighted_penalized_ms=_weighted(rows,'penalized_ms','arrived'),
                mean_holding=sum(float(r['holding']) for r in rows)/8,
                mean_replicas=sum(int(r['replicas']) for r in rows)/8,
                A_parameter_grad_norm=info['raw_gradient_norm'] if a else None,
                A_clipped_norm=info.get('clipped_norm'), A_KL_896=shift.get('latent_kl'),
                B_coordinate_grad_norm=None if a else info['raw_gradient_norm'],
                B_KL_4=info.get('latent_kl'), score_rms=shift['rms_shift'],
                host_share=shift['shares']['host'], interaction_share=shift['shares']['interaction'],
                **{'B_after_'+k:val for k,val in zip(COORDS,info.get('after',[None]*4),strict=True)})


def _read(root):
    rows = _rows(root/'train.csv')
    require(len(rows)==256,'Expected 256 training samples')
    prior, stamps, summary = {}, {}, []
    for v in range(8):
        batch = _rows(root/f'batch{v}.csv')
        require(batch == rows[32*v:32*(v+1)],'Training table differs from batch')
        info = json.loads((root/f'update{v+1}.json').read_bytes())
        for s,p in ARMS:
            sub = [r for r in batch if (int(r['seed']),r['policy'])==(s,p)]
            stats = info[f's{s}_{p}']
            summary.append(_batch(sub,s,p,v,stats,prior.get((s,p))))
            prior[s,p] = stats
        for r in batch:
            mark = (r['request_sha256'],r['arrived'],r['tail_requests'])
            require(stamps.setdefault(r['demand'],mark) == mark,'Unpaired requests')
    require(len({x[0] for x in stamps.values()}) == 32,'Repeated demand')
    return rows, summary


def _frame(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#bdc9d6')
    ax.grid(axis='y',color='#e0e7ef',lw=.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)


def _samples(rows):
    fig = Figure(figsize=(16,10),layout='constrained')
    fig.suptitle('V5    /    Independent training windows    /    8 samples per update',
                 color='#17304b',weight='bold',size=16)
    axes = fig.subplots(4,4,sharex=True,sharey='row')
    metrics = [('reward','Raw reward'),('completed_ms','Completed E2E (ms)'),
               ('penalized_ms','Penalized E2E (ms)'),('timeouts','Timeouts (count)')]
    for j,(s,p) in enumerate(ARMS):
        sub = [r for r in rows if (int(r['seed']),r['policy'])==(s,p)]
        x = [8*int(r['version'])+int(r['index'])+1 for r in sub]
        require(x==list(range(1,65)),'Out-of-order training samples')
        color = '#b54b19' if p=='A' else '#00796f'
        axes[0,j].set_title(f'Seed {s}    /    {p}',color=color,weight='bold')
        for i,(metric,title) in enumerate(metrics):
            ax = axes[i,j]
            _frame(ax)
            for b in range(0,64,16):
                ax.axvspan(b+.5,b+8.5,color='#eef2f7',lw=0,zorder=0)
            ax.scatter(x,[float(r[metric]) if r[metric] else np.nan for r in sub],
                       color=color,marker='o' if p=='A' else 'D',s=17,alpha=.9)
            ax.set_xticks([1,*range(8,65,8)])
            ax.set_xlim(-.5,65.5)
            ax.margins(y=.1)
            if j==0:
                ax.set_ylabel(title)
            if i==3:
                ax.set_xlabel('Sample in collection order')
    return fig


def _updates(summary):
    fig = Figure(figsize=(13,9),layout='constrained')
    fig.suptitle('V5    /    Sequential parameter updates    /    Separate coordinate systems',
                 color='#17304b',weight='bold',size=16)
    axes = fig.subplots(3,2)
    metrics = [('A_parameter_grad_norm','A    /    Network gradient before clipping'),
               ('B_coordinate_grad_norm','B    /    Four-coordinate gradient'),
               ('A_KL_896','A    /    KL in 896 dimensions'),
               ('B_KL_4','B    /    KL in 4 dimensions')]
    for ax in axes.flat:
        _frame(ax)
        ax.set_xticks(range(1,9))
    for ax,(metric,title) in zip(axes[:2].flat,metrics):
        ax.set_title(title,fontsize=11)
        for s,style,color in [(15,'o-','#195281'),(16,'s--','#a7421e')]:
            sub = [r for r in summary if r['seed']==s and r['policy']==metric[0]]
            ax.plot(range(1,9),[r[metric] for r in sub],style,color=color,label=f'Seed {s}',
                    markerfacecolor='none',ms=8 if s==15 else 4)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False,fontsize=9)
    for ax,s in zip(axes[2],SEEDS):
        sub = [r for r in summary if r['seed']==s and r['policy']=='B']
        ax.set_title(f'B    /    Seed {s}    /    Coefficients after each step',fontsize=11)
        for k,style in zip(COORDS,('o-','s--','^-.','D:')):
            ax.plot(range(1,9),[r['B_after_'+k] for r in sub],style,label=k,ms=4)
        ax.legend(frameon=False,fontsize=9,ncol=2)
        ax.set_xlabel('Update')
    return fig


def run(root, out):
    rows, summary = _read(root)
    out.mkdir(parents=True,exist_ok=False)
    table(out/'batches.csv',summary)
    for filename,fig in [('raw_training.png',_samples(rows)),('updates.png',_updates(summary))]:
        with (out/filename).open('xb') as f:
            fig.savefig(f,format='png',dpi=150)
    result = dict(samples=len(rows),updates=len(summary),physical_gs_added=0,
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())})
    dump(out/'training.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    print(run(args.root,args.out))
