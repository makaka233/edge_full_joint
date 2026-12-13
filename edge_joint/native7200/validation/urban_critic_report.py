"""V6 zero-window reranking audit and post-hoc physical explanation."""
import argparse
from hashlib import sha256
import math
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import torch

from .environment_b import dump, table
from .environment_b_pair import H, require
from .urban_v3_audit import verify_files
from .urban_v3_report import _rows
from .urban_v6 import CASES, ROOT, city_profile, digest, join, predictions
from .urban_v6_data import ARCHIVE, archive, layout, read
from .urban_v6_frequency import audit
from .urban_v6_metrics import evaluate, MODELS


def bottleneck(seconds, x, chain, arrivals):
    """Optimistic throughput if each stage alone could use its entire assigned CPU."""
    rates = (x[chain]/seconds[chain]).sum(1)
    idx = int(np.argmin(rates))
    rate = float(rates[idx])
    # Every completed request must complete this stage by the last arrival's deadline.
    limit = math.floor((H+1.50001)*rate)
    return chain[idx], rate, arrivals/(H*rate), max(0, arrivals-limit)


def pressure(folder, records, hw, kind):
    seconds = np.array(hw['work_by_host_CU'])/np.array(hw['cpu_CU_s'])
    summary = {(int(r['demand']),r['arm']):r for r in records}
    rows = []
    for key in sorted({int(r['demand']) for r in records}):
        d = folder/str(key)
        xs = {a:layout(p[0],hw) for a,p in read(d/'plans.json').items()}
        totals = {a:0 for a in xs}
        for r in _rows(d/'services.csv'):
            arm = r['arm']
            x = xs[arm]
            count, lost = int(r['arrived']), int(r['timeouts'])
            stage, rate, ratio, minimum = bottleneck(seconds,x,hw['services'][int(r['service_id'])],count)
            require(minimum<=lost and int(r['demand'])==key,'Invalid physical bound')
            totals[arm] += lost
            entry = summary[key,arm]
            rows.append(dict(split=kind, demand=key, slot=int(entry['slot']), arm=arm,
                             window_arrived=int(entry['arrived']),window_timeouts=int(entry['timeouts']),
                             service=r['service'], arrived=count,
                             timeouts=lost, stage=stage, hosts=','.join(map(str,np.flatnonzero(x[stage]))),
                             stage16_rate=float((x[16]/seconds[16]).sum()),
                             isolated_per_second=rate, pressure=ratio, min_missed=minimum,
                             penalized_ms=float(r['penalized_ms'] or 0)))
        require(all(int(summary[key,a]['timeouts'])==v for a,v in totals.items()),'Lost cohort')
    require(len(rows)==len(records)*10,'Service population changed')
    return rows


def local_dispatch(d, rows, hw):
    """Original NPY host ids are one-based, zero means a stage was not assigned."""
    data = np.load(d/'requests.npy',mmap_mode='r',allow_pickle=False)
    x = read(d/'plans.json')
    check = read(d/'verified.json')
    out = []
    for row in rows:
        n, arm = row['arrived'],row['arm']
        hosts = np.load(d/f'{arm}_hosts.npy',mmap_mode='r',allow_pickle=False)
        require(sha256(hosts).hexdigest()==check['arms'][arm]['cpu']['hosts_sha256'],'Host drift')
        nodes = layout(x[arm][0], hw)
        util = read(d/f'{arm}.jsonl')['utilization']
        for sid,chain in enumerate(hw['services']):
            chosen = hosts[:n][data['service'][:n]==sid]
            for i,j in enumerate(chain):
                counts = np.bincount(chosen[:,i],minlength=33)
                require(len(counts)==33 and not counts[1:][~nodes[j]].any(),'Illegal dispatch')
                for k in np.flatnonzero(nodes[j]):
                    out.append(dict(demand=row['demand'],arm=arm,stage=j,host=k,
                                    dispatches=int(counts[k+1]),cpu_util=util[k]))
    return out


def summary(rows):
    groups = []
    for split in ('train','test'):
        group = [r for r in rows if r['split']==split]
        for s in sorted({r['service'] for r in group}):
            ss = [r for r in group if r['service']==s]
            groups.append(dict(split=split,service=s,windows=len(ss),
                               arrivals=sum(r['arrived'] for r in ss),
                               timeouts=sum(r['timeouts'] for r in ss),
                               max_pressure=max(r['pressure'] for r in ss),
                               above_one=sum(r['pressure']>1 for r in ss),
                               max_penalized_ms=max(r['penalized_ms'] for r in ss)))
    return groups


def choices(rows):
    for group in ('all','17','18'):
        for _,slot,key in CASES:
            group_rows = [r for r in rows if r['demand']==key and group in ('all',str(r['seed']))]
            best = max(group_rows,key=lambda r:r['reward'])
            for model in MODELS:
                first = max(group_rows,key=lambda r:r[model])
                require(sum(first[model]-r[model]<=1e-10 for r in group_rows)==1,'Ambiguous top')
                yield dict(group=group,demand=key,slot=slot,model=model,arm=first['arm'],
                           reward=first['reward'],timeouts=first['timeouts'],best=best['arm'],
                           regret=best['reward']-first['reward'])


def _style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#bfccd8')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e6eaf0')
    ax.tick_params(length=0,pad=6)


def graphs(out, result, rows, stress):
    navy, blue, coral, green = '#203551','#2874b5','#c14b33','#007e76'
    fig = Figure(figsize=(12,4.6),layout='constrained')
    left,right = fig.subplots(1,2)
    for ax in (left,right):
        _style(ax)
    freq = _rows(out/'frequency.csv')
    for i,gs in enumerate((2,4,8)):
        ys = sorted(float(r['cosine']) for r in freq if int(r['gs'])==gs)
        center = np.median(ys)
        left.scatter(i+np.linspace(-.21,.21,len(ys)),ys,s=14,color=blue,alpha=.55)
        left.plot([i-.25,i+.25],[center,center],lw=2.4,color=coral)
        left.text(i,center+.05,f'{center:.3f}',color=coral,ha='center',weight='bold')
    left.set(xticks=[0,1,2],xticklabels=['2 GS','4 GS','8 GS'],ylim=(-.04,1.18),
             ylabel='Cosine vs. original 8-GS direction',xlabel='Same-policy subsets, sorted within each group')
    left.set_title('Actor  /  16 archived updates',color=navy,loc='left',weight='bold',pad=12)
    for name,color,label in [('seed17',coral,'Seed 17'),('seed18',blue,'Seed 18'),('all',green,'All pairs')]:
        ys = [100*result['metrics'][m][name]['accuracy'] for m in MODELS[:4]]
        right.plot(range(4),ys,'o-',color=color,label=label,lw=2)
        for j,y in enumerate(ys):
            right.text(j,y+1 if name!='all' else y-2.7,f'{y:.1f}',ha='center',color=color,fontsize=9)
    right.axhline(75,ls='--',color=navy,lw=1)
    right.set(xticks=range(4),xticklabels=['32','64','128*','256'],ylim=(42,83),
              xlabel='Optimizer updates     * preregistered',ylabel='Paired accuracy (%)')
    right.set_title('Critic  /  same 2,048 sample visits',color=navy,loc='left',weight='bold',pad=12)
    right.legend(ncol=3,loc='lower right',frameon=False,fontsize=9)
    fig.savefig(out/'frequency.png',dpi=160)

    fig = Figure(figsize=(12,4.8),layout='constrained')
    left,right = fig.subplots(1,2)
    for ax in (left,right):
        _style(ax)
    for split,color,label in [('train',blue,'V5 training'),('test',coral,'V6 holdout')]:
        sub = [r for r in stress if r['service']=='speech' and r['split']==split]
        left.scatter([r['pressure'] for r in sub],[100*r['timeouts']/r['arrived'] for r in sub],
                     s=22,alpha=.72,color=color,label=label)
    left.axvline(1,color=navy,lw=1,ls='--')
    left.set(xlabel='Arrival rate / bottleneck capacity in isolation',ylabel='Speech timeouts (%)')
    left.legend(loc='upper left',frameon=False)
    left.set_title('Speech  /  observed after execution',color=navy,loc='left',weight='bold',pad=12)
    special = {'s17_b0':coral,'s17_a2':blue,'s18_a2':green}
    for i,(_,_,key) in enumerate(CASES):
        for j,row in enumerate(r for r in rows if r['demand']==key):
            name = row['arm']
            right.scatter(i+(j-5.5)*.035,row['reward'],s=27 if name in special else 12,
                          color=special.get(name,'#aab6c3'),label=name if i==0 and name in special else None)
    right.set(xticks=range(8),xticklabels=[str(key)[-2:] for _,_,key in CASES],
              xlabel='Independent tape (202720xx)',ylabel='Raw reward')
    right.legend(frameon=False,loc='lower left',fontsize=9)
    right.set_title('All 96 raw windows  /  12 layouts per tape',color=navy,loc='left',weight='bold',pad=12)
    fig.savefig(out/'pressure.png',dpi=160)


def review(prep, run, out, local):
    torch.set_num_threads(1)
    require(all(p.resolve().parent==ROOT.resolve() for p in (prep,run,out)), 'V6 path')
    out.mkdir(exist_ok=False)
    receipt = read(run/'receipt.json')
    before = read(prep/'receipt.json')
    require(receipt['preflight_receipt']==digest(prep/'receipt.json')
            and receipt['lock']==before['lock']==digest(prep/'lock.json')
            and receipt['commit']==before['commit'] and receipt['physical_gs']==96
            and read(prep/'identity.json')==read(run/'identity.json'),'Lock mismatch')
    verify_files(prep,before['hashes'],local)
    verify_files(run,receipt['hashes'],local)
    hw = city_profile()['hardware']
    original = read(prep/'lock.json')
    x,y,records = archive(hw)
    locked,history = predictions(hw,original['bank'],x,y,before['commit'])
    require(locked==original and audit(ARCHIVE,out)==read(prep/'frequency.json'),'Prediction drift')
    table(out/'updates.csv',history)
    for file in ('updates.csv','frequency.csv'):
        require(_rows(prep/file)==_rows(out/file),'Optimizer or subset records changed')
    blocks, dispatch = [], []
    for day,slot,k in CASES:
        folder = run/str(k)
        group, check = read(folder/'group.json'), read(folder/'verified.json')
        require(check['status']=='PASS' and group['start_seconds']==(12*day+slot)*H
                and check['request_sha256']==read(folder/'input.json')['abi_sha256']
                and group['scheduler_sha256']==read(prep/'identity.json')['physics']['scheduler']['s24'],
                'Group mismatch')
        for r in group['rows']:
            verified = check['arms'][r['arm']]
            require(verified['layout_sha256']==r['matrix_sha256'] and r['request_sha256']==check['request_sha256']
                    and abs(verified['reward']-r['reward'])<1e-7 and r['arrived']==check['target_requests']
                    and r['max_work_error']<=1e-6 and r['max_capacity_error']<=1e-8,'Unverified sample')
        blocks.append(group['rows'])
        if local:
            dispatch.extend(local_dispatch(folder,group['rows'],hw))
    rows,tapes = join(locked,blocks,{r['request_sha256'] for r in records})
    result = evaluate(rows,out)
    require(result==read(run/'result.json') and sum(tapes.values())==receipt['distinct']
            and sum(r['arrived'] for r in rows)==receipt['scored'],'Reranking drift')
    for file in ('pairs.csv','metrics.csv'):
        require(_rows(run/file)==_rows(out/file),'Pair or metric record changed')
    stress = pressure(ARCHIVE,_rows(ARCHIVE/'train.csv'),hw,'train')
    stress.extend(pressure(run,rows,hw,'test'))
    table(out/'pressure.csv',stress)
    table(out/'services.csv',summary(stress))
    table(out/'choices.csv',list(choices(rows)))
    if local:
        table(out/'dispatch.csv',dispatch)
    graphs(out,result,rows,stress)
    evidence = dict(commit=receipt['commit'], predictions=len(rows), actor_subsets=176, local=local,
                    new_gs=0, passed=result['passed'], run_receipt=digest(run/'receipt.json'),
                    hashes={p.name:digest(p) for p in sorted(out.iterdir())})
    dump(out/'check.json',evidence)
    print('REPLAYED',evidence)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('prep','run','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--local',action='store_true')
    review(**vars(parser.parse_args()))
