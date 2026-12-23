"""Offline audit of the REBUILD150 Windows archive. No action generation or step."""
import os
import sys
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from training.environment import CURRENT_ENGINE, OBSERVER, Environment, load_library, read_catalog, read_routes
from training.rollout import stamp, pairing, screen, unpack, summarize, assess, progress_between
from training.flow_checks import compare_reference
from training.learning import reward

ROOT = Path('runs/results/REBUILD150')
ZIP = ROOT/'REBUILD150-results-20261223-185312.zip'
OUT = ROOT/'audit-5b30f4'
RUN = 'run-20261223-153950-5b30f4/'
HIGH = 73350
STAGES = ['S%d%s' % (i, role) for i in range(1,9)
          for role in (['索引','核验'] if i in [1,8] else ['预处理','索引','核验'])]
COLS = [f'n{j+1}' for j in range(22)]
SEEDS = [148101,148102]


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def load():
    assert __debug__ and digest(ZIP)=='b8aeddc8ee3b67d7374f9ff4e807083aa050bf98c40c134f1dd55a58ffcd7b1d'
    with ZipFile(ZIP) as archive:
        assert len(set(archive.namelist()))==len(archive.namelist())==547 and archive.testzip() is None
        status = json.loads(archive.read(RUN+'status.json'))
        v, cfg = status['version'],status['config']
        assert status['state']=='done' and v['commit']=='edec640702070b9447e746a13b7c52e675acf7b4'
        assert all(digest(k)==h for k,h in v['source'].items())
        assert digest(CURRENT_ENGINE)==v['engine']==cfg['engine_sha256']
        assert digest(OBSERVER)==cfg['observer_sha256']
        assert cfg == (json.loads(Path('configs/deployment.json').read_bytes()) |
                       json.loads(Path('configs/flow.json').read_bytes()))
        data = {}
        for line in archive.read(RUN+'metrics.jsonl').splitlines():
            m = json.loads(line)
            key = s,kind,u = m['seed'],m['kind'],m['update']
            d = json.loads(archive.read(RUN+f'{s}-{kind}-{u:04}.json'))
            assert m==d['metrics'] and key not in data
            data[key] = d
        assert len(data)==542
    return status,data


def save(name, records):
    table = pd.DataFrame(records)
    table.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    return table


def audit():
    status,data = load()
    cfg = status['config']
    official, observer = load_library(),load_library(OBSERVER)
    catalog = read_catalog(official)
    assert np.array_equal(catalog.stages,read_catalog(observer).stages)
    need = catalog.stages[:,6:8].astype(int)
    small, index, verify = [test for test in (need[:,0]==2,need[:,0]>=16,need[:,0]==8)]
    routes = read_routes(official).astype(bool)
    adjacent = np.flatnonzero(np.diff(catalog.stages[:,0])==0)

    @lru_cache(None)
    def quota(s, training):
        # The profile shuffles quotas at reset only. No calls to step.
        with Environment(observer if training else official,s,168,occupancy=True) as env:
            f = env.resources()
            key = stamp(*env.observe(),f)
            assert env.report().time==0
        cap = f[32:96].reshape(2,32).T.astype(int)
        assert cap.sum(0).tolist()==[864,13504]
        return cap,key

    def layout(v,s,training):
        x = unpack(v['packed']).astype(int)
        n = x.sum(1)
        assert n.tolist()==v['copies'] and n.min()>=1
        cap,_ = quota(s,training)
        used = x.T@need
        free = cap-used
        assert free.min()>=0
        extra = ((free[None]>=need[:,None]).all(2) & (x==0)).sum(1)
        # Additional 2/4 replicas can coexist. Per-row opportunities cannot be summed.
        light = np.minimum((free//[2,4]).min(1),6-x[small].sum(0)).sum()
        out = dict(copies=n.sum(),single=(n==1).sum(),light=n[small].sum(),
                   idx=n[index].sum(),verify=n[verify].sum(),ram=used[:,0].sum()/864,
                   ssd=used[:,1].sum()/13504,add_light=light,
                   idx_options=(extra[index]>0).sum(),verify_options=(extra[verify]>0).sum(),
                   colocated=(x[adjacent]*x[adjacent+1]).any(1).sum(),
                   **dict(zip(COLS,n)), **{f'free{j+1}':int(a) for j,a in enumerate(extra)})
        return out,x

    events, metrics, evaluation, dev, periods, finals = [],[],[],[],[],[]
    calls = sum(status['observer_checks'].values())
    traces = []
    for model in SEEDS:
        key = str(model)
        lane_state = {}
        for u in range(1,257):
            d = data[model,'train',u]
            m = d['metrics']
            metrics.append(dict(model=model,update=u,**{k:m[k] for k in
                ('reward','copies','risk','value_loss','grad','traffic_loss')},**m['traffic'],
                **{k+'_grad':a for k,a in m['grad_by_head'].items()}))
            assert len(d['transitions'])==4
            for t,block in enumerate(d['transitions']):
                assert len(block)==8
                for lane,v in enumerate(block):
                    s = v['seed']
                    prior = lane_state.get(lane)
                    if prior:
                        assert prior['seed']==s and prior['period']+1==v['period']
                    else:
                        assert v['period']==1
                    start = prior['pending'] if prior else 0
                    assert bool(v['reason'])==v['risk'] and v['terminal']==(v['risk'] or v['settled'])
                    assert reward(v['delta'],v['risk'])==v['reward']
                    lane_state[lane] = None if v['terminal'] else v
                    features,_ = layout(v,s,True)
                    events.append(dict(model=model,update=u,block=16*((u-1)//16+1),lane=lane,offset=t,
                        start=start,seconds=v['delta']/v['arrivals'],**features,**{k:v[k] for k in
                        ('seed','period','pending','reason','risk','settled','delta','arrivals','reward','advantage','value')}))
            tail = events[-32:]
            for k in ('risk','arrivals','settled'):
                assert sum(r[k] for r in tail)==m[k]
            assert np.isclose(sum(r['delta'] for r in tail),m['residence_s'])
            for k in ('reward','copies'):
                assert np.isclose(np.mean([r[k] for r in tail]),m[k])
        calls += 8192
        for kind,points,ids in [('dev',[0]+cfg['checkpoints'],'development_seeds'),
                                ('holdout',[0,256],'test_seeds'),('enabled',[256],'probe_seeds'),
                                ('disabled',[256],'probe_seeds')]:
            for u in points:
                d = data[model,kind,u]
                rows = d['rows']
                assert [r['seed'] for r in rows]==cfg[ids]
                result = screen(rows)
                assert all(d['metrics'][k]==v for k,v in result.items())
                dev.append(dict(model=model,kind=kind,update=u,**result))
                for row in rows:
                    s,steps = row['seed'],row['steps']
                    calls += len(steps)
                    horizon = 168 if kind=='holdout' else 4
                    assert summarize(s,row['rep'],steps,horizon)==row
                    assert steps[0]['stamp']==quota(s,False)[1]
                    traces.append((s,steps))
                    for v in steps[:horizon]:
                        layout(v,s,False)
                    evaluation.append(dict(model=model,kind=kind,update=u,scene=s,
                        first_copies=sum(steps[0]['copies']),first_single=steps[0]['copies'].count(1),
                        first_idx=sum(np.array(steps[0]['copies'])[index]),first_verify=sum(np.array(steps[0]['copies'])[verify]),
                        **{k:row[k] for k in ('status','reason','peak_pending','sum_s','delay','seconds')}))
                    if kind!='holdout' or u!=256:
                        continue
                    start = time = area = arrived = 0
                    seq = []
                    for t,v in enumerate(steps[:168],1):
                        a,f = v['report'],v['risk']
                        dt = a['time']-time
                        delta = f['area']-area
                        new = a['arrived']-arrived
                        features,x = layout(v,s,False)
                        link = v['links']['busiest']
                        forced = []
                        for j in adjacent:
                            paths = routes[x[j].astype(bool)][:,x[j+1].astype(bool)]
                            if paths[:,:,link].all():
                                forced.append(j+1)
                        services = v.get('service_area')
                        if services:
                            assert np.isclose(sum(services),delta,rtol=1e-7,atol=.001)
                        seq.append(dict(model=model,scene=s,period=t,start=start,end=a['pending'],
                            risk=f['reason'],high_s=f['high'],span=dt,delta=delta,arrivals=new,
                            seconds=delta/new,cpu_busy=v['cpu']['busy']/dt,link=link,
                            link_busy=v['links']['busy']/dt,link_shared=v['links']['shared']/dt,
                            forced=len(forced),forced_rows=' '.join(map(str,forced)),
                            top_service=1+np.argmax(services) if services else None,
                            top_share=max(services)/delta if services else None,**features))
                        start,time,area,arrived = a['pending'],a['time'],f['area'],a['arrived']
                    seq[-1]['delta']+=row['area']-area
                    seq[-1]['seconds']=seq[-1]['delta']/seq[-1]['arrivals']
                    assert np.isclose(sum(i['delta'] for i in seq),row['area'])
                    periods.extend(seq)
                    j = len(seq)-1
                    while j and seq[j-1]['end']>=HIGH:
                        j-=1
                    if not row['failed']:
                        j = int(np.argmax([i['delta'] for i in seq]))
                    origin = seq[j]
                    slow = [i for i in seq if i['seconds']>=10]
                    finals.append(dict(model=model,scene=s,hours=min(336,row['seconds']/3600),
                        status=row['status'],delay=row['delay'],reason=row['reason'],periods=len(seq),
                        final_start=seq[-1]['start'],final_end=seq[-1]['end'],final_span=seq[-1]['span'],
                        slow=len(slow),slow_share=sum(i['delta'] for i in slow)/row['area'],
                        peak_period=max(seq,key=lambda i:i['delta'])['period'],
                        peak_share=max(i['delta'] for i in seq)/row['area'],
                        **{'focus_'+k:origin[k] for k in ('period','start','end','seconds','copies','single',
                            'cpu_busy','link','link_busy','link_shared','forced','forced_rows','top_service','top_share')}))
        a,b = [data[model,'holdout',u]['rows'] for u in (0,256)]
        assert assess(a,b,cfg['test_seeds'])==status['assessment'][key]
        comp = compare_reference(model,b)
        assert comp==status['comparison148'][key]
        for rec,other in zip(finals[-8:],comp['pairs'],strict=True):
            rec['prev_hours'] = other['previous_stop_h']
        on,off = [data[model,k,256]['rows'] for k in ('enabled','disabled')]
        assert dict(enabled=screen(on),disabled=screen(off),paired=progress_between(off,on),
                    first_changed=sum(a['steps'][0]['packed']!=b['steps'][0]['packed']
                                      for a,b in zip(on,off)))==status['ablation'][key]
    pairing(traces)
    print('Recorded calls including observer checks',status['calls'],'accounted',calls)
    # Training folds tail calls into the last action. Only a bound can be verified.
    ends = sum(r['period']==168 for r in events)
    assert ends==3 and status['calls']-calls==3 and status['calls']-calls<=3*ends
    (OUT/'verification.json').write_text(json.dumps(dict(version=status['version'],run=RUN,sha256=digest(ZIP),
        calls=status['calls'],directly_counted=calls,training_reached_end=ends,
        entries=547,records=len(data),decisions=len(events),holdout_periods=len(periods),
        physical_calls_in_audit=0),indent=2),encoding='utf-8')
    save('episodes',evaluation)
    save('checkpoints',dev)
    save('two_weeks',finals)
    save('periods',periods)
    save('metrics',metrics)
    return save('training',events)


def analysis(a):
    late = a[a['update']>192]
    summaries,stages = [],[]
    for (s,k),g in a.groupby(['model','block']):
        n = g[COLS].to_numpy()
        summaries.append(dict(model=s,last=k,n=len(g),reward=g.reward.mean(),copies=g.copies.mean(),
            single=g.single.mean(),under1=((~g.risk)&(g.seconds<1)).mean(),risk=g.risk.mean(),
            seconds=g.delta.sum()/g.arrivals.sum(),median=g.seconds.median(),p90=g.seconds.quantile(.9),
            completed_median=g.loc[~g.risk,'seconds'].median(),
            completed_p90_lower=g.loc[~g.risk,'seconds'].quantile(.9,interpolation='lower'),
            ram=g.ram.mean(),ssd=g.ssd.mean(),heavy_share=g.loc[g.seconds>=10,'delta'].sum()/g.delta.sum(),
            two_three=np.isin(n,[2,3]).mean(),five=(n>=5).mean()))
    for s,g in late.groupby('model'):
        for j,col in enumerate(COLS,1):
            n = g[col]
            free = g['free'+str(j)]
            stages.append(dict(model=s,stage=STAGES[j-1],row=j,mean=n.mean(),can_add=(free>0).mean(),
                mean_extra_hosts=free.mean(),three_and_free=((n==3)&(free>0)).sum(),
                can_reach_five=(free+n>=5).mean(),**{f'n{k}':(n==k).sum() for k in range(1,33)}))
    save('stages',stages)
    windows = save('windows',summaries)
    # Recompute GAE for every intra-batch transition with an observed successor.
    # A partial batch ends with a bootstrap under the pre-update value model.
    gamma,lam = .99,.95
    assert (json.loads(Path('configs/deployment.json').read_bytes())['gamma'],
            json.loads(Path('configs/deployment.json').read_bytes())['gae_lambda'])==(gamma,lam)
    prev = a.shift(8)
    next_step = a.shift(-8)
    complete = (a.offset<3)|a.risk|a.settled
    pred = a.reward-a.value+gamma*(next_step.value+lam*next_step.advantage).where(~(a.risk|a.settled),0)
    np.testing.assert_allclose(pred[complete],a.advantage[complete],rtol=1e-5,atol=5e-6)
    mask = (a.start>=HIGH)&a.risk
    assert (a.seed[mask]==prev.seed[mask]).all() and (prev.pending[mask]==a.start[mask]).all()
    pairs = pd.DataFrame(dict(model=a.model,seed=a.seed,update=a['update'],period_B=a.period,
        crossing=(a.offset==0),start_A=prev.start,start_B=a.start,end_B=a.pending,
        seconds_A=prev.seconds,adv_A=prev.advantage,adv_B=a.advantage,value_A=prev.value,
        reward_A=prev.reward,reward_B=a.reward))[mask].copy()
    # B terminates. Replacing only the truncated bootstrap by the lambda mixture
    # with the recorded terminal reward leaves the original targets otherwise intact.
    pairs['old_bootstrap'] = np.where(pairs.crossing,(pairs.adv_A+pairs.value_A-pairs.reward_A)/gamma,
                                      a.value[mask])
    pairs['adv_A_with_stop'] = pairs.reward_A-pairs.value_A+gamma*((1-lam)*pairs.old_bootstrap+lam*pairs.reward_B)
    z = pairs[~pairs.crossing]
    np.testing.assert_allclose(z.adv_A,z.adv_A_with_stop,atol=6e-6)
    save('credit',pairs)
    print(pairs[pairs['update']>192].groupby('crossing')[['seconds_A','adv_A','adv_B','adv_A_with_stop']].mean())
    return windows


def charts(a,w):
    os.environ['MPLCONFIGDIR']=str(OUT.resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'axes.labelcolor':'#405165','axes.titlecolor':'#132b41','xtick.color':'#45596d','ytick.color':'#45596d',
        'xtick.labelsize':9,'ytick.labelsize':9,'font.size':11,'axes.axisbelow':True})
    colors=['#037773','#4d53b7']
    ink='#122a41'
    red='#b6432b'
    pale='#dde6ec'
    pdf = PdfPages(OUT/'REBUILD150.pdf')
    def page(num,title,sub,shape=(2,2)):
        fig,axs = plt.subplots(*shape,figsize=(13.6,8.7),squeeze=False)
        fig.subplots_adjust(left=.085,right=.955,top=.79,bottom=.115,hspace=.42,wspace=.24)
        fig.text(.055,.945,'AGENT-D    /    REBUILD150                                     2026.12.23     •     5b30f4',fontsize=10,color=colors[0],weight='bold')
        fig.text(.055,.886,title,fontsize=21,weight='bold',color=ink)
        fig.text(.055,.845,sub,fontsize=11,color='#45596d')
        fig.text(.946,.94,f'0{num}   /   06',ha='right',color=ink)
        return fig,axs.flatten()
    def finish(fig,name,foot):
        fig.text(.055,.035,foot,fontsize=9.5,color='#45596d')
        pdf.savefig(fig)
        fig.savefig(OUT/(name+'.png'),dpi=144)
        plt.close(fig)
    def title(ax,txt,pct=False):
        ax.set_title(txt,loc='left',pad=10,fontsize=12,weight='bold')
        ax.grid(axis='y',color=pale)
        ax.tick_params(length=0,pad=6)
        if pct: ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    def lines(ax,k,name,pct=False,log=False):
        title(ax,name,pct)
        for i,s in enumerate(SEEDS):
            g=w[w.model==s]
            ax.plot(g['last'],g[k],color=colors[i],marker='o',linewidth=2,ms=4,label=str(s))
        ax.set_xticks([16,64,112,160,208,256])
        if log: ax.set_yscale('log')
        elif k not in ('copies','ram','ssd'): ax.set_ylim(bottom=0)
        ax.legend(frameon=False,ncol=2,fontsize=9)
    f,q=page(1,'训练后低时延期增加，极端时延仍主导均值','两个独立初始化，每点为连续 16 批的 512 次调用，包含停算期。横轴为更新批次。')
    lines(q[0],'reward','平均即时奖励')
    lines(q[1],'under1','未停算且分摊低于 1 秒',True)
    lines(q[2],'seconds','新增驻留总量 ÷ 到达总数（秒）')
    lines(q[3],'risk','停算次数 ÷ 调用次数',True)
    finish(f,'01_training','每期分摊包含旧请求在本期经历的时间。奖励按名义请求量计算。训练期策略持续变化，不能作为固定策略的验收结果。')
    f,q=page(2,'典型部署期和最慢的部署期相差很大','每个分位数的统计单位是部署期。虚线为 1 秒。下图统计第 193–256 批，每个初始化各 2,048 期。')
    lines(q[0],'median','每期分摊的中位数（秒，对数轴）',log=True)
    lines(q[1],'p90','每期分摊的 P90（秒，对数轴）',log=True)
    for ax in q[:2]: ax.axhline(1,ls='--',color=red,lw=1)
    late=a[a['update']>192]
    bins=[0,.5,1,10,100,np.inf]
    for j,ax in enumerate(q[2:]):
        title(ax,['各区间占调用次数的比例','各区间占已发生驻留总量的比例'][j],True)
        for i,s in enumerate(SEEDS):
            g=late[late.model==s]
            v=np.histogram(g.seconds,bins,weights=g.delta if j else None)[0]
            ax.bar(np.arange(5)+(i-.5)*.34,v/v.sum(),width=.32,color=colors[i],label=str(s))
        ax.set_xticks(range(5),['<0.5','0.5–1','1–10','10–100','≥100 秒'])
        ax.legend(frameon=False,fontsize=9)
    finish(f,'02_delay','区间左闭右开。停算期只计实际观察到的驻留，未估算尚未完成的时延。图中 P90 不能解释为单个请求的 P90。')
    f,q=page(3,'副本总数集中在 60–64 份附近，节点仍有增配空间','资源占用按归档矩阵与场景初始配额逐节点核算。每个节点上的 RAM 和 SSD 限制同时生效。')
    lines(q[0],'copies','每张图的平均副本总数')
    lines(q[1],'two_three','恰好 2 或 3 份的阶段占比',True)
    lines(q[2],'ram','全网 RAM 使用率',True)
    lines(q[3],'ssd','全网 SSD 使用率',True)
    finish(f,'03_resources','副本数量没有统一的最优目标。全网余量不等于每个业务阶段都可使用的余量。')
    f,q=page(4,'不同阶段的副本数接近，可用位置差异很大','第 193–256 批。下图逐阶段独立核算能否在不动其他副本的情况下直接新增一份，各阶段的可用位置不能相加。',(2,1))
    stages=pd.read_csv(OUT/'stages.csv')
    for j,ax in enumerate(q):
        title(ax,['每阶段平均副本数','至少有一个合法空位的比例'][j],bool(j))
        for i,s in enumerate(SEEDS):
            y=stages[stages.model==s][['mean','can_add'][j]]
            ax.bar(np.arange(22)+(i-.5)*.38,y,width=.37,color=colors[i],label=str(s))
        ax.set_ylim(0,[3.8,1.25][j])
        ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
        ax.set_xticks(range(22),[v[:2]+'\n'+v[2:] for v in STAGES])
    finish(f,'04_stages','每份预处理占用 2 GiB RAM 和 4 GiB SSD，索引占用 16–22 GiB RAM，核验占用 232–328 GiB SSD。')
    f,q=page(5,'两周验收仅 3 条结清，均超过 5 秒','同一组 8 个场景。灰色短线为 REBUILD148 停算时间。REBUILD150 以 336 小时为观察上限，时长包含积压期。',(1,2))
    h=pd.read_csv(OUT/'two_weeks.csv')
    for s,ax in zip(SEEDS,q):
        rows=h[h.model==s]
        title(ax,f'初始化 {s}   /   观察小时数')
        for i,r in enumerate(rows.itertuples()):
            cc=red if r.reason else colors[0]
            ax.barh(i,r.hours,height=.48,color=cc)
            ax.plot([r.prev_hours]*2,[i-.27,i+.27],lw=3,color='#8a9aa9')
            txt=f'{r.hours:.1f} h' if r.reason else f'{r.delay:.2f} 秒'
            ax.text(r.hours+6,i,txt,va='center',fontsize=9,color=cc)
        ax.set_yticks(range(8),[f'场景 {i+1}' for i in range(8)])
        ax.invert_yaxis()
        ax.set_xlim(0,415)
        ax.set_xticks([0,84,168,252,336])
        ax.grid(False)
        ax.grid(axis='x',color=pale)
    finish(f,'05_holdout','红色为风险停算，绿色为自然结清。绿色条末标记该场景的完整平均请求时延。两组均无可计算的八场景整体时延。')
    f,q=page(6,'严重积压发生时，链路忙碌与跨批反馈值得分开检查','左图仅计期初在途低于 73,350 且未停算的两周验收部署期。右图取训练最后 64 批中高积压后下一期停算的 31 对。',(1,2))
    f.subplots_adjust(top=.72,bottom=.20,wspace=.30)
    periods=pd.read_csv(OUT/'periods.csv')
    periods=periods[(periods.start<HIGH)&(periods.risk==0)]
    title(q[0],'各组内出现该现象的比例',True)
    for i,(slow,g) in enumerate(periods.groupby(periods.seconds>=10)):
        vals=[(g.link_busy>=.99).mean(), (g.cpu_busy>=.99).mean(), (g.single>0).mean()]
        bars=q[0].bar(np.arange(3)+(i-.5)*.36,vals,width=.34,color=[colors[0],red][i],
                      label=('低于 10 秒' if not slow else '至少 10 秒')+f'（{len(g)} 期）')
        q[0].bar_label(bars,labels=[f'{v:.1%}' for v in vals],padding=4,fontsize=9)
    q[0].set_xticks(range(3),['最忙链路\n忙碌 ≥ 99%','最忙 CPU\n忙碌 ≥ 99%','至少有一个阶段\n仅一份副本'])
    q[0].set_ylim(0,.8)
    q[0].legend(frameon=False)
    pairs=pd.read_csv(OUT/'credit.csv')
    title(q[1],'形成积压的动作 A 获得的平均优势值')
    means=pairs[pairs['update']>192].groupby('crossing')[['adv_A','adv_A_with_stop']].mean()
    bars=q[1].bar([0,1,2],[means.iloc[0,0],means.iloc[1,0],means.iloc[1,1]],width=.66,color=[colors[0],red,colors[1]])
    q[1].bar_label(bars,fmt='%.2f',padding=5)
    q[1].set_xticks(range(3),['同批 23 对\n原记录','跨批 8 对\n原记录','相同跨批 8 对\n纳入停算复算'])
    q[1].set_ylim(-15,0)
    f.text(.085,.103,'左图显示伴随关系。右图固定原价值估计，只补入实际发生的下一期停算回报，未改变权重或执行新动作。',color=ink)
    finish(f,'06_failure','10 秒为已发生驻留增量与本期到达数的比值分界，仅用于描述。优势值衡量相对训练基线的反馈，不代表单个动作的真实因果贡献。')
    pdf.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with patch.object(Environment,'step',side_effect=AssertionError('offline only')):
        training = audit()
        charts(training,analysis(training))
