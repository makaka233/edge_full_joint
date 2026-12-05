"""Raw lifecycle curves with request-weighted completion statistics and explicit resets."""
import numpy as np
from scripts.exp107_report import offset

def curves(root,c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    zs=[c.read(f) for f in sorted((root/'compact').glob('*.json'))]
    if not zs:return []
    target=root/'figures';target.mkdir(exist_ok=True)
    train=sorted([z for z in zs if z.get('train') or z.get('stage')=='DS'],key=lambda z:offset(z['run']))
    names={z['run'] for z in train}
    groups=([('training_raw',train)] if train else [])+[(z['run'],[z]) for z in zs if z['run'] not in names]
    for name,episodes in groups:
        fig,ax=plt.subplots(10,1,figsize=(15,23),sharex=True)
        for z in episodes:
            rows=z['rows'];base=(8 if z['run']=='T.partial' else offset(z['run'])) if name=='training_raw' else 0
            xs=[base+r['period'] for r in rows];color='tab:blue' if z.get('stage')=='DS' else 'tab:orange'
            # Full records are consulted only for old engineering compact files lacking these summaries.
            full=None;blob=None
            if any(('cpu_utilization_mean' not in r and 'cpu' not in r) or 'true_completed' not in r for r in rows):
                blob=c.read(root/f"episodes/{z['run']}.json");full=blob['rows']
            def cpu(i,kind):
                r=rows[i];k='cpu_utilization_'+kind
                if k in r:return r[k]
                items=(full[i] if full else r).get('cpu',[])
                values=[x['utilization'] for x in items]
                return (np.mean(values) if kind=='mean' else max(values)) if values else np.nan
            complete=[]
            for r in rows:
                if 'true_completed' in r:n=r['true_completed'];total=r['true_completed_sum']
                else:
                    done=[q for q in blob['ledger'] if r['start']<=q['arrival']<r['end'] and q['finish'] is not None]
                    n=len(done);total=sum(q['finish']-q['arrival'] for q in done)
                complete.append(1000*total/n if n else np.nan)
            ax[0].plot(xs,[r['reward_raw'] for r in rows],'.-',ms=1,lw=.5,color=color)
            ax[1].plot(xs,complete,'.-',ms=1,lw=.5,color='tab:blue',label='真实完成')
            ax[1].plot(xs,[1000*r['e2e_penalized'] for r in rows],'.-',ms=1,lw=.5,color='tab:red',label='惩罚')
            ax[2].plot(xs,[r.get('lifecycle',{}).get('active_users',np.nan) for r in rows],lw=.7,color='black',label='全网')
            for i in range(4):ax[2].plot(xs,[r.get('lifecycle',{}).get('region_users',[np.nan]*4)[i] for r in rows],lw=.5,label=f'区域{i}')
            ax[3].plot(xs,[r.get('demand_rate',np.nan) for r in rows],lw=.6,label='本期条件期望')
            ax[3].plot(xs,[r['requests']/24 for r in rows],lw=.6,label='实际到达/24秒')
            ax[4].plot(xs,[cpu(i,'mean') for i in range(len(rows))],lw=.6,label='节点均值')
            ax[4].plot(xs,[cpu(i,'max') for i in range(len(rows))],lw=.6,label='节点最大值')
            ax[5].plot(xs,[r.get('t_action',1) for r in rows],'.',ms=2,color=color,label='R=1 / KEEP=0')
            ax[5].scatter(xs,[int(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix']) for r in rows],s=1,color='black',label='实际变化')
            ax[6].plot(xs,[r['backlog_out'] for r in rows],lw=.6,label='窗口末积压')
            ax[6].plot(xs,[r['censored'] for r in rows],'.-',lw=.5,ms=1,label='到达批次截尾')
            ax[7].plot(xs,[1000*r['p99'] for r in rows],'.-',lw=.5,ms=1,color=color)
            ax[8].plot(xs,[r['holding_cost'] for r in rows],lw=.6,label='holding')
            ax[8].plot(xs,[r['switch_cost'] for r in rows],lw=.6,label='switch（含首槽初始化）')
            ax[8].plot(xs,[r['holding_cost']+r['switch_cost'] for r in rows],lw=.6,label='total')
            ax[9].plot(xs,[r.get('utility_train') for r in rows],'.-',lw=.5,ms=1,color=color)
        labels=['原始环境Reward','请求批次E2E / ms','活跃人数','请求/物理秒','实际CPU利用率','动作与布局变化','积压 / 截尾请求','惩罚P99 / ms','资源费用','实际T训练效用']
        for a,label in zip(ax,labels):
            a.set_ylabel(label);a.grid(alpha=.2)
            handles,ls=a.get_legend_handles_labels();unique=dict(zip(ls,handles))
            if unique:a.legend(unique.values(),unique.keys(),fontsize=8,loc='upper right')
        if name=='training_raw' and root.name.startswith('seed'):
            for boundary in (5040,6384,6552,6720,6888):
                for a in ax:a.axvline(boundary,color='gray',ls='--',lw=.4)
        ax[0].set_title(name+'：全部原始点，回合重置断线；蓝色D/S，橙色T/评价；无平滑/裁剪')
        ax[-1].set_xlabel('累计训练GS（评价为回合步）；1GS=24物理秒代表2宏观小时；时延为真实任务时间')
        fig.tight_layout();fig.savefig(target/(name+'.png'),dpi=120);plt.close(fig)
    vals=sorted([z for z in zs if z['run'].startswith('val.')],key=lambda z:offset(z['run']))
    if vals:
        fig,ax=plt.subplots(4,1,figsize=(13,11),sharex=True)
        for policy in ('2h',None):
            vs=[z for z in vals if z.get('policy')==policy];xs=[offset(z['run']) for z in vs]
            for a,k,scale in zip(ax,['reward_sum','task_e2e','task_penalized','p99'],[1,1000,1000,1000]):
                a.plot(xs,[z['metrics'][k]*scale if z['metrics'][k] is not None else np.nan for z in vs],'.-',label=policy or '自主T');a.legend();a.grid(alpha=.2)
        for a,label in zip(ax,['固定评价Reward总和','请求加权完成E2E ms','请求加权惩罚E2E ms','惩罚P99 ms']):a.set_ylabel(label)
        ax[-1].set_xlabel('累计训练GS；同一用户计划/请求流，每次168×24秒+8秒tail')
        fig.tight_layout();fig.savefig(target/'fixed_validation.png',dpi=130);plt.close(fig)
    tests=[z for z in zs if z['run'].startswith('test.')]
    if tests:
        fig,ax=plt.subplots(2,2,figsize=(14,9))
        for i,a in enumerate(ax.flat):
            for z in tests:
                if int(z['run'].split('.')[1])!=i:continue
                h=z['metrics']['holding_intervals'];label=z['run'].split('.')[-1]
                a.hist(h['complete_hours'],bins=np.arange(0,339,6),histtype='step',label=f"{label}；末尾右删失{h['right_censored_hours']}h")
            a.set_title(f'独立场景{i}');a.set_xlabel('完整保持段 / 宏观小时（2h对应24物理秒）');a.set_ylabel('完整段数量');a.legend(fontsize=8)
        fig.tight_layout();fig.savefig(target/'holding_distribution.png',dpi=130);plt.close(fig)
    return zs
