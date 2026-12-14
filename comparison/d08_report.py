"""D08_IMPL01 archived-result validation and unsmoothed learning curves."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = 7200
MODEL_TAG = re.compile(
    r'^eval-(val|final)-(base|pressure)-(13|14)-(\d+)-(mean|draw|hold)-(\d+)$')
STATIC_TAG = re.compile(r'^eval-(val|final)-strong-(\d+)$')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                    encoding='utf8')


def descriptor(tag):
    match = MODEL_TAG.fullmatch(tag)
    if match:
        split, variant, init, epoch, mode, seed = match.groups()
        return dict(split=split, variant=variant, init=int(init),
                    epoch=int(epoch), mode=mode, seed=int(seed))
    match = STATIC_TAG.fullmatch(tag)
    if match:
        split, seed = match.groups()
        return dict(split=split, variant='strong', init=None, epoch=None,
                    mode='static', seed=int(seed))
    raise ValueError('Unexpected evaluation name '+tag)


def same_physics(a, b, label):
    """Compare distinct model labels while retaining every physical result."""
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys()==b.keys(), label+' keys')
        for k in a:
            if k != 'tag':
                same_physics(a[k], b[k], label+'/'+k)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a)==len(b), label+' length')
        for i, (x, y) in enumerate(zip(a, b)):
            same_physics(x, y, label+'/'+str(i))
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        require(isinstance(b, (int, float)) and
                np.isclose(a, b, rtol=1e-10, atol=1e-8), label+' numeric')
    else:
        require(a==b, label+' differs')


def aggregate(rows):
    rows = sorted(rows, key=lambda x: x['seed'])
    count = sum(not x['severe'] for x in rows)
    complete = count==len(rows)
    return dict(n=len(rows), settled=count, seeds=[x['seed'] for x in rows],
                original_return=float(np.mean([x['original_return'] for x in rows]))
                if complete else None,
                mean_ms=float(np.average([x['mean_ms'] for x in rows],
                          weights=[x['arrivals'] for x in rows])) if complete else None,
                p95_range_ms=[min(x['p95_ms_bin'] for x in rows),
                              max(x['p95_ms_bin'] for x in rows)] if complete else None,
                p99_range_ms=[min(x['p99_ms_bin'] for x in rows),
                              max(x['p99_ms_bin'] for x in rows)] if complete else None,
                stop_periods=[x['periods'] if x['severe'] else None for x in rows],
                stop_seconds=[x['stop_s'] if x['severe'] else None for x in rows],
                first_period_passed=sum(x['periods']>=2 for x in rows),
                reversal_period_passed=sum(x['periods']>=4 for x in rows),
                peak=max(x['peak'] for x in rows))


def plots(out, rows, groups, checkpoints, inits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'svg.hashsalt': 'D08_IMPL01'})
    colors = {'base': '#566875', 'pressure': '#007F87'}
    styles = {13: '-', 14: '--'}
    plotted = {}
    for mode in ('mean','draw'):
        fig, ax = plt.subplots(1, 3, figsize=(13.5,4.0), constrained_layout=True)
        for variant in ('base', 'pressure'):
            for init in inits:
                data = [groups[('val',variant,init,e,mode)] for e in checkpoints]
                y = [[d[k] if d[k] is not None else np.nan for d in data]
                     for k in ('settled','original_return','mean_ms')]
                label = f'{variant}, init {init}'
                for a, values in zip(ax, y):
                    a.plot(checkpoints, values, linestyle=styles[init], marker='o',
                           markersize=4, color=colors[variant], label=label)
                plotted[label+'/'+mode] = [int(np.isfinite(a).sum()) for a in y]
        strong = groups.get(('val','strong',None,None,'static'))
        if strong and strong['settled']==strong['n']:
            for a, key in zip(ax, ('settled','original_return','mean_ms')):
                a.axhline(strong[key], color='#B46A1C', linestyle=':', linewidth=1.7,
                          label='strong static')
        for i, title in enumerate(('Completed 8-hour traces',
                                    'Original 4-period return',
                                    'Request-weighted mean latency')):
            ax[i].set_title(title)
            ax[i].set_xlabel('Training batch')
            ax[i].xaxis.set_major_locator(MaxNLocator(integer=True))
            ax[i].grid(axis='y',alpha=.2)
        ax[0].set_ylabel('Completed / 4')
        ax[0].set_ylim(-.15,4.2)
        ax[0].set_yticks(range(5))
        ax[1].set_ylabel('Original return')
        ax[2].set_ylabel('Milliseconds')
        ax[0].legend(fontsize=8,loc='best')
        for i in (1,2):
            available = any(g[('original_return','mean_ms')[i-1]] is not None
                            for k,g in groups.items()
                            if k[0]=='val' and k[1]!='strong' and k[4]==mode)
            if not available:
                ax[i].text(.5,.58,'No model checkpoint completed\nall four validation traces',
                           ha='center',va='center',transform=ax[i].transAxes,fontsize=10,
                           bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        fig.suptitle('D08 input comparison — '+('deterministic mean' if mode=='mean'
                                               else 'one matched random draw'))
        fig.supxlabel('Unsmoothed held-out results. Failed reward and latency stay missing.',
                      fontsize=9)
        for suffix in ('png','svg'):
            fig.savefig(out/f'learning-{mode}.{suffix}',dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1,2,figsize=(11.5,4.0),constrained_layout=True)
        for ax, init in zip(axes,inits):
            selected = [r for r in rows if r['split']=='val' and r['init']==init and r['mode']==mode]
            for variant in ('base','pressure'):
                for seed in sorted(set(r['seed'] for r in selected)):
                    a=sorted((r for r in selected if r['variant']==variant and r['seed']==seed),
                             key=lambda r:r['epoch'])
                    y=[min(r['stop_s'],4*H)/3600 for r in a]
                    ax.plot([r['epoch'] for r in a],y,color=colors[variant],alpha=.65,
                            linestyle='-' if seed%2 else '--',marker='.',markersize=4,
                            label=f'{variant}, seed {seed}')
            ax.axhline(8,color='#B46A1C',linestyle=':',linewidth=1)
            ax.set(title=f'Initialization {init}',xlabel='Training batch',
                   ylabel='Hours reached before stop',ylim=(0,8.2))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis='y',alpha=.2)
            ax.legend(fontsize=7,ncol=2,loc='best')
        fig.suptitle('D08 actual simulation progress — '+mode)
        fig.supxlabel('Eight hours indicates the arrival horizon. Completion is reported separately.',
                      fontsize=9)
        for suffix in ('png','svg'):
            fig.savefig(out/f'progress-{mode}.{suffix}',dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for row_index, init in enumerate(inits):
            selected=[r for r in rows if r['split']=='val' and r['init']==init and r['mode']==mode]
            seeds=sorted(set(r['seed'] for r in selected))
            seed_styles=('-', '--', '-.', ':')
            any_valid=False
            for variant in ('base','pressure'):
                for seed_index, seed in enumerate(seeds):
                    data=sorted((r for r in selected if r['variant']==variant and r['seed']==seed),
                                key=lambda r:r['epoch'])
                    for col,key in enumerate(('original_return','mean_ms')):
                        values=[r[key] if r[key] is not None else np.nan for r in data]
                        any_valid=any_valid or bool(np.isfinite(values).any())
                        axes[row_index,col].plot([r['epoch'] for r in data], values,
                            color=colors[variant], linestyle=seed_styles[seed_index], marker='.',
                            label=f'{variant}, {seed}')
            for col,title in enumerate(('Original return','Latency (ms)')):
                ax=axes[row_index,col]
                ax.set(title=f'Initialization {init} — {title}',xlabel='Training batch')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.grid(axis='y',alpha=.2)
                if not any_valid:
                    ax.text(.5,.5,'No complete 8-hour model trace',ha='center',va='center',
                            transform=ax.transAxes)
            axes[row_index,0].legend(fontsize=7,ncol=2)
        fig.suptitle('D08 individual validation traces — '+mode)
        fig.supxlabel('Failed traces have no original return or completed-latency value.',fontsize=9)
        for suffix in ('png','svg'):
            fig.savefig(out/f'individual-{mode}.{suffix}',dpi=180)
        plt.close(fig)
    return plotted


def report(folder, out):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, summary = read(folder/'manifest.json'), read(folder/'summary.json')
    require(manifest['sha']==summary['sha'],'run revision')
    require(summary.get('complete', False), 'evaluation still running')
    configuration = read(ROOT/'configs/environment.yaml')
    services = read(ROOT/'configs/services.yaml')
    reward = read(ROOT/'configs/training.yaml')['reward']
    for name in ('configs/environment.yaml','configs/services.yaml','configs/training.yaml'):
        require(manifest['code'][name]==file_hash(ROOT/name),'configuration changed '+name)
    stage = np.array([services['ram_stage'],services['ssd_stage']]).T
    host = np.array([configuration['ram_node'],configuration['ssd_node']]).T
    rates = {}
    masks, trials, rows, failures, missing_failures = {}, {}, [], set(), set()
    executed = proposed = states = 0
    train_paths = sorted(folder.glob('train-*.json'))
    eval_paths = [folder/(tag+'.json') for tag in sorted(summary['results'])]
    expected_tags=set()
    for split,seeds,epochs in [('val',manifest['validation'],manifest['checkpoints']),
                               ('final',manifest['confirm'],[0,8])]:
        for seed in seeds:
            expected_tags.add(f'eval-{split}-strong-{seed}')
            for variant in manifest['variants']:
                for init in manifest['initializations']:
                    for epoch in epochs:
                        for mode in (('mean','draw','hold') if epoch==8 else ('mean','draw')):
                            expected_tags.add(f'eval-{split}-{variant}-{init}-{epoch}-{mode}-{seed}')
    require(set(summary['results'])==expected_tags,'missing or extra evaluation trajectories')
    with np.load(folder/'static.npz') as z:
        strong=z['strong'].copy()
    for path in train_paths+eval_paths:
        t = read(path)
        tag, seed = t['tag'], t['seed']
        require(path.stem==tag, 'trial name')
        require(len(t['tapes'])==4, 'four tapes')
        require(rates.setdefault(seed,t['tapes'])==t['tapes'], 'changed tape '+tag)
        require(t['periods']==len(t['period_data']), 'period count')
        if t['severe']:
            require(t['mean_ms'] is None and t['original_return'] is None, 'failed score')
            require(t['p95_ms_bin'] is None and t['p99_ms_bin'] is None, 'failed quantile')
            require(t['peak']>2500 and abs(t['longest_over_s']-30)<1e-6,
                    'stop guard '+tag)
        else:
            require(t['periods']==4 and t['arrivals']==t['completed'] and
                    t['outstanding']==0 and t['mean_ms'] is not None and
                    t['original_return'] is not None,'incomplete success '+tag)
            require(np.isfinite(t['original_return']) and np.isfinite(t['mean_ms']),
                    'nonfinite result')
        states += t['periods']
        with np.load(folder/(tag+'.npz')) as z:
            masks[tag] = [z[f'{tag}-p{p+1}-x'].copy() for p in range(t['periods'])]
            for p, period in enumerate(t['period_data']):
                stem = f'{tag}-p{p+1}'
                x = masks[tag][p]
                require(x.shape==(len(period['branches']),28,32), 'mask shape')
                require(np.isin(x,[0,1]).all() and x.any(2).all(), 'binary coverage')
                require((x.transpose(0,2,1)@stage<=host+1e-6).all(), 'storage')
                if '-strong-' in tag:
                    np.testing.assert_array_equal(x[0],strong)
                proposed += len(x)
                executed += len(set(period['reuse']))
                for b,(a,mask) in enumerate(zip(period['branches'],x)):
                    require(a['matrix_sha']==sha256(mask.tobytes()).hexdigest(),'matrix SHA')
                    require(a['replicas']==int(mask.sum()), 'replica count')
                    ref = period['reuse'][b]
                    require(0<=ref<=b, 'forward reuse')
                    np.testing.assert_array_equal(mask,x[ref])
                    same_physics(a,period['branches'][ref],stem+'/reuse')
                    if a['severe']:
                        require(a['mean_ms'] is None and a['score'] is None,'failed arm score')
                        cp=folder/f'{stem}-b{b}.chk'
                        if ref==b and cp.exists():
                            require(a['failure_sha']==file_hash(cp),'failed checkpoint SHA')
                            failures.add(cp.name)
                        elif ref==b:
                            require(isinstance(a['failure_sha'],str) and len(a['failure_sha'])==64,
                                    'missing failure fingerprint')
                            missing_failures.add(cp.name)
                    else:
                        footprint=2/32*np.sum((mask.T@stage)/host)
                        value=-(reward['delay_weight']*(a['mean_ms']/1000+a['carry_s'])
                                + reward['holding_weight']*footprint)
                        require(abs(a['score']-value)<1e-7,'local score')
                if tag.startswith('train-'):
                    flips=(x[0]!=x[1:]).sum((1,2))
                    np.testing.assert_array_equal(flips,period['flips'])
                    def pref(a,b):
                        if a['severe']!=b['severe']:
                            return float(b['severe'])-float(a['severe'])
                        if a['severe']:
                            return a['elapsed']/(H+a['elapsed'])-b['elapsed']/(H+b['elapsed'])
                        d=a['score']-b['score']
                        return d/(1+abs(d))
                    w=[[pref(period['branches'][0],a),
                        float(a['severe'])-float(period['branches'][0]['severe'])]
                       for a in period['branches'][1:]]
                    np.testing.assert_allclose(w,period['weights'],atol=1e-12)
        trials[tag]=t
        if tag.startswith('eval-'):
            compact={k:v for k,v in t.items() if k not in ('period_data','tapes')}
            same_physics(compact,summary['results'][tag],'summary/'+tag)
            row=descriptor(tag)
            row.update(compact)
            rows.append(row)
    updates=read(folder/'updates.json')
    require(updates['sha']==manifest['sha'],'update revision')
    require(sum(u['states'] for u in updates['updates'])==
            sum(trials[p.stem]['periods'] for p in train_paths),'training state accounting')
    for u in updates['updates']:
        for role in u['roles']:
            for block in role.get('blocks',{}).values():
                require(0<=block['kl']<=.020000001,'KL cap')
    initial=[]
    for tag,t in trials.items():
        if tag.startswith('eval-') and '-base-' in tag:
            d=descriptor(tag)
            if d['epoch']==0:
                other=tag.replace('-base-','-pressure-')
                same_physics(t,trials[other],tag+' initial pair')
                for x,y in zip(masks[tag],masks[other]):
                    np.testing.assert_array_equal(x,y)
                initial.append([tag,other])
    for init in manifest['initializations']:
        for seed in manifest['train'][:2]:
            tag=f'train-base-{init}-{seed}'
            other=f'train-pressure-{init}-{seed}'
            same_physics(trials[tag],trials[other],tag+' first batch')
            for x,y in zip(masks[tag],masks[other]):
                np.testing.assert_array_equal(x,y)
            initial.append([tag,other])
    checkpoints=[]
    for variant in manifest['variants']:
        for init in manifest['initializations']:
            for epoch in manifest['checkpoints']:
                path=folder/f'{variant}-{init}-round{epoch}.pt'
                side=read(path.with_suffix('.json'))
                require(side['sha']==manifest['sha'] and side['variant']==variant and
                        side['init']==init and side['epoch']==epoch,'model identity '+path.name)
                require(isinstance(side['sha256'],str) and len(side['sha256'])==64,
                        'missing model fingerprint '+path.name)
                available=path.is_file()
                if available:
                    require(side['sha256']==file_hash(path),'model hash '+path.name)
                checkpoints.append(dict(file=path.name,sha256=side['sha256'],verified=available))
    require(len(train_paths)==len(manifest['variants'])*len(manifest['initializations'])*
            len(manifest['train']), 'missing training trials')
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ('split','variant','init','epoch','mode'))].append(row)
    expected={'val':manifest['validation'],'final':manifest['confirm']}
    groups={}
    for key, items in grouped.items():
        require(sorted(r['seed'] for r in items)==sorted(expected[key[0]]),'missing evaluation '+str(key))
        groups[key]=aggregate(items)
    fields=['tag','split','variant','init','epoch','mode','seed','severe','periods',
            'arrivals','completed','outstanding','mean_ms','original_return','p95_ms_bin',
            'p99_ms_bin','peak','stop_s','longest_over_s','seconds','tail_s']
    with (out/'trajectories.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    rendered=plots(out,rows,groups,manifest['checkpoints'],manifest['initializations'])
    overview=[dict(zip(('split','variant','init','epoch','mode'),key),**value)
              for key,value in groups.items()]
    paired={}
    for split in expected:
        for mode in ('mean','draw'):
            vals=[]
            for init in manifest['initializations']:
                for seed in expected[split]:
                    x=trials[f'eval-{split}-base-{init}-8-{mode}-{seed}']
                    y=trials[f'eval-{split}-pressure-{init}-8-{mode}-{seed}']
                    success=not x['severe'] and not y['severe']
                    vals.append(dict(init=init,seed=seed,base_settled=not x['severe'],
                                     pressure_settled=not y['severe'],
                                     return_delta=y['original_return']-x['original_return'] if success else None,
                                     latency_reduction_ms=x['mean_ms']-y['mean_ms'] if success else None))
            paired[split+'-'+mode]=vals
    result=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                run_sha=manifest['sha'],train_trials=len(train_paths),eval_trials=len(eval_paths),
                states=states,proposed=proposed,executed=executed,
                physical_seconds=sum(t['seconds'] for t in trials.values()),
                tail_seconds=sum(t['tail_s'] for t in trials.values()),
                verified_failure_files=len(failures),verified_models=checkpoints,
                missing_failure_files=sorted(missing_failures),
                missing_model_files=[x['file'] for x in checkpoints if not x['verified']],
                identical_initial_pairs=initial,groups=overview,paired_last=paired,
                plotted_points=rendered)
    write(out/'review.json',result)
    print(json.dumps(dict(train_trials=len(train_paths),eval_trials=len(eval_paths),
                          verified_failure_files=len(failures),initial_pairs=len(initial),
                          model_files_verified=sum(x['verified'] for x in checkpoints),
                          model_files_missing=sum(not x['verified'] for x in checkpoints),
                          failure_files_missing=len(missing_failures)),ensure_ascii=False),flush=True)
    return result

