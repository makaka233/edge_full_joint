"""Independent replay-free review of saved evidence, never a policy input."""
import json

import numpy as np

from simulation.build207 import ROOT


def read(folder, name='report.json'):
    return json.loads((folder/name).read_text(encoding='utf8'))


def occupancy(w, trace, end, alpha):
    """Lower bound on sum(T - alpha*wire), in seconds, conditional on this tape.

    Short requests pay their upload plus CPU occupancy. Price the intrinsic
    work at v seconds per reference node-second, debit the maximum achievable
    speed surplus integral per node. Long requests pay at least (1-alpha)*D
    after D seconds. The smaller charge is safe without knowing which are
    long. Separate release windows can over-debit, never under-debit.
    """
    if not (0 <= alpha < 1 and end > 0 and end % 300 == 0 and end<=len(w['cpu'])*300):
        raise ValueError('alpha or end')
    speed = w['speed']
    supply = w['cpu'] * speed
    # floor_s uses the fastest empty *eligible* host. Recover the common
    # work unit only when one globally fastest host can run each stage.
    top = supply.max(0).argmax()
    if ((w['ram'][top]+1e-9 < w['r']).any() or (w['ssd'][top]+1e-9 < w['s']).any()
            or not np.allclose(w['work']*speed, w['reference_seconds'][:, None],
                               rtol=1e-12, atol=0)):
        raise ValueError('cannot reconstruct intrinsic work')
    total = 0.
    for k in range(end//300):
        sample = trace[(trace[:,2]>=k*300) & (trace[:,2]<(k+1)*300)]
        if not len(sample):
            continue
        up = sample[:,3]
        work = (sample[:,8]-up)*supply.max()
        rate = supply[k]
        later = supply[min(k+1, end//300-1)]  # last executed frame held at drain
        # Every dual price gives a valid inequality. Restricting the grid
        # only weakens the certificate. No simulation parameters change.
        price = (1/rate)[:,None]
        charge = up + price*work
        cost = 300*np.maximum(price*rate-1, 0.).sum(1)
        excess = np.maximum(price*later-1, 0.).sum(1)
        best = 0.
        for seconds in (2,5,10,20,40,80):
            potential = np.minimum(charge,(1-alpha)*seconds).sum(1)
            best = max(best, (potential-cost-seconds*excess).max())
        total += best
    return float(total)


def boundary(left, right):
    a, b = read(left), read(right)
    for key in ('tape','seed','horizon','sha','dll','all_requests'):
        if a[key]!=b[key]:
            raise ValueError(key)
    if a['trigger']!='hold' or b['trigger']!='periodic' or a['horizon']!=14400:
        raise ValueError('expected two-step control pair')
    keys = ('open','pinned','backlog_node_s','outstanding_link_mib')
    state = {k:a['decisions'][1][k] for k in keys}
    if state != {k:b['decisions'][1][k] for k in keys}:
        raise ValueError('mismatched pre-action physical state')
    with np.load(left/'account.npz') as h, np.load(right/'account.npz') as r:
        for k in h.files:
            # The last three populated summary fields are profiling times.
            if not np.array_equal(h[k][:8,:25] if k=='meta' else h[k][:8],
                                  r[k][:8,:25] if k=='meta' else r[k][:8]):
                raise ValueError(('different prefix', k))
        if not np.array_equal(h['target'][7], h['target'][-1]):
            raise ValueError('hold changed')
        state['changed_bits'] = int(np.count_nonzero(r['target'][7]!=r['target'][-1]))
    old = np.load(left/'requests.npy', mmap_mode='r')
    new = np.load(right/'requests.npy', mmap_mode='r')
    settled = old[old[:,7]<7200]
    if not np.array_equal(settled, new[new[:,7]<7200]):
        raise ValueError('changed completions in common prefix')
    for raw in (old,new):
        if ((raw[:,2]<7200)&(raw[:,7]>=7200)).sum()!=state['open']:
            raise ValueError('unfinished requests at decision')
    return dict(sha=a['sha'], q=a['all_requests'], tape=a['tape'],
                settled_before=int(len(settled)), **state,
                J_ms=[a['delay_ms'],b['delay_ms']], wall_s=[a['seconds'],b['seconds']])


def review(panel, left, right):
    p = read(panel, 'panel.json')
    if p['state']!='settled' or not p['screen']:
        raise ValueError('require complete screening evidence')
    alphas = (0.,.5,.8,.9,.95)
    lower = {a:0. for a in alphas}
    q = 0
    hindsight = 0.
    diagnostics = []
    for seed in p['seeds']:
        folder = panel/f'{seed}_joint'
        reports = {k:read(panel/f'{seed}_{k}') for k in p['arms']}
        target = reports['joint']
        n = target['all_requests']
        if any(r['tape']!=target['tape'] or r['sha']!=p['sha'] or
               r['all_requests']!=n or r['request_audit']['floor_sha256']!=
               target['request_audit']['floor_sha256'] for r in reports.values()):
            raise ValueError('pair mismatch')
        chosen = min((k for k in reports if k!='whole'),key=lambda k:reports[k]['delay_ms'])
        hindsight += n*reports[chosen]['delay_ms']
        q += n
        with np.load(folder/'world.npz') as w:
            world = dict(w)
            raw = np.load(folder/'requests.npy', mmap_mode='r')
            for alpha in alphas:
                lower[alpha] += occupancy(world, raw, p['horizon'], alpha)
        diagnostics.append(dict(seed=seed, q=n, best_ex_post=chosen, ms=reports[chosen]['delay_ms'],
                                whole=reports['whole']['delay_ms'], joint=target['delay_ms'],
                                portfolio=reports['portfolio']['delay_ms']))
    if q!=p['requests_per_arm']:
        raise ValueError('bad panel count')
    bounds = {a:1000*t/q/(1-.15*a) for a,t in lower.items()}
    return dict(panel_sha=p['sha'], q=q, perfect_selection_ms=hindsight/q,
                conditional_bounds_ms=bounds, best_bound_ms=max(bounds.values()),
                systems=diagnostics, continuity=boundary(left, right))


def plot(panel, left, right, directory):
    """Two distinct experiments. Never pool the four-hour diagnostic into screening."""
    import os
    os.environ.setdefault('MPLCONFIGDIR', str((ROOT/'mpl').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    p = read(panel, 'panel.json')
    names = {entry.name for entry in fontManager.ttflist}
    font = next((name for name in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC']
                 if name in names), 'sans-serif')
    plt.rcParams.update({'font.family':font,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.axisbelow':True, 'axes.labelcolor':'#344e63',
                         'xtick.color':'#344e63', 'ytick.color':'#344e63'})
    fig,(a,b)=plt.subplots(1,2,figsize=(13.6,5.3),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(left=.104,right=.966,top=.74,bottom=.21,wspace=.32)
    fig.text(.035,.90,'REBUILD207-C    开发系统的时延与跨期积压',size=19,
             weight='bold',color='#152f46')
    arms = ('whole','colocate','portfolio','joint')
    labels = ('整体部署','共置后逐段调度','强策略组合','联合启发式')
    y = np.arange(len(arms))
    a.set_title(f"四系统开发对照  /  每种方法 {p['requests_per_arm']:,} 个请求",
                loc='left',pad=14)
    a.set_yticks(y, labels)
    a.invert_yaxis()
    a.set_xlim(0,635)
    a.grid(axis='x',color='#e4e9ec')
    a.axvline(400,color='#a44739',lw=1.8,ls='--',zorder=5)
    base = np.zeros(len(arms))
    for field,caption,color in [('upload','上传','#8fabc0'),('cpu','计算','#296891'),
                                ('ingress','入口','#76c9c0'),('middle','阶段间','#dc853a')]:
        t = np.array([p['metrics'][k][field] for k in arms])
        a.barh(y,t,left=base,height=.52,color=color,label=caption)
        base+=t
    for i,x in enumerate(base):
        a.text(x+6,i,f'{x:.1f}',va='center',weight='bold',color='#152f46')
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.34),ncol=4,frameon=False)
    a.set_xlabel('平均端到端时延（ms）    虚线为 400 ms 上限')
    b.set_title(f"跨期对照  /  系统 {read(left)['seed']}  ·  4 小时轨迹",
                loc='left',pad=14)
    b.grid(axis='y',color='#e4e9ec')
    b.axvline(2,color='#657885',lw=1,ls='--')
    for path,label,color,marker in [(left,'保持原部署','#b35641','o'),
                                    (right,'外部触发重部署','#007e74','s')]:
        with np.load(path/'account.npz') as data:
            m = data['meta'][:-1]
            b.plot(m[:,4]/3600,m[:,1],label=label,color=color,marker=marker,
                   markersize=4,linewidth=1.8)
    b.set_xticks([0,1,2,3,4])
    b.set_xlabel('物理时间（小时）    虚线为第二次部署机会')
    b.set_ylabel('每 15 分钟边界未完成的请求数')
    b.legend(loc='lower center',bbox_to_anchor=(.5,-.34),frameon=False,ncol=2)
    fig.savefig(directory/'diagnostic.png',dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    from training.physical207 import revision, save
    ap = argparse.ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('--panel', default='C')
    ap.add_argument('--hold', default='C_hold')
    ap.add_argument('--redeploy', default='C_redeploy')
    args = ap.parse_args()
    if any(not label.isascii() or not label.replace('_','').isalnum()
           for label in vars(args).values()):
        ap.error('invalid label')
    directory = ROOT/args.label
    directory.mkdir(parents=True,exist_ok=False)
    data = review(ROOT/args.panel, ROOT/args.hold, ROOT/args.redeploy)
    save(directory/'review.json',dict(audit_sha=revision(), **data))
    plot(ROOT/args.panel, ROOT/args.hold, ROOT/args.redeploy, directory)
    print(json.dumps(data,allow_nan=False,indent=2))
