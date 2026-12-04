"""Raw curves and result tables; no training or implicit model selection."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from edge_joint import matched_service as e
def light(root):
    return [e.read(f) for f in sorted((root/'compact').glob('*.json'))] if (root/'compact').exists() else []
def curves(root,zs,prefix):
    out=root/'figures';out.mkdir(parents=True,exist_ok=True)
    paths=[];tr=[z for z in zs if z.get('train')]
    if tr:
        fig,ax=plt.subplots(8,1,figsize=(15,19),sharex=True,layout='constrained')
        for z in tr:
            rows=z['rows'];offset=z['case'].get('training_start',0)
            # Isolated smoke is DS8 followed by T80; its original smoke cases
            # have no formal training offset. Never overlay their GS axes.
            if prefix.startswith('smoke_') and z.get('stage')=='T':offset=8
            x=[offset+r['period'] for r in rows];col='tab:orange' if z.get('stage')=='T' else 'tab:blue'
            def mean(r):return 1000*r['true_completed_sum']/r['true_completed'] if r.get('true_completed') else np.nan
            fields=[[r['reward_raw'] for r in rows],[mean(r) for r in rows],[1000*r['e2e_penalized'] for r in rows],
                [r['lifecycle']['active_users'] for r in rows],[r['holding_cost']+r['switch_cost'] for r in rows],
                [int(r['active_matrix']!=r['old_matrix']) for r in rows],[r['backlog_out'] for r in rows],[r['censored'] for r in rows]]
            for a,v in zip(ax,fields):a.plot(x,v,'.-',ms=1,lw=.5,color=col)
        for a,t in zip(ax,['原始训练Reward','真实完成E2E（ms）','惩罚E2E（ms）','活跃用户','持有+切换费用','实际矩阵变化（含BOOT）','窗口末未完成请求','截止截尾']):a.set_ylabel(t);a.grid(alpha=.2)
        ax[-1].set_xlabel('累计训练GS；每GS为24秒代表性物理窗口／2小时宏观周期')
        fig.suptitle(prefix+'：原始逐步记录；蓝=D/S，橙=T；每个独立物理回合断线，无平滑/删点')
        f=out/f'{prefix}_training.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    vals=sorted([z for z in zs if z['run'].startswith('val.')],key=lambda z:(z.get('training_gs',0),z['run']))
    if vals:
        fig,ax=plt.subplots(4,1,figsize=(12,11),sharex=True,layout='constrained')
        for policy in ('T','2h'):
            vv=[z for z in vals if ('T' if z.get('policy') is None and z['arm']=='multi' else '2h')==policy]
            if not vv:continue
            x=[z.get('training_gs',0) for z in vv]
            for a,k,scale in zip(ax,('reward_sum','task_e2e','task_penalized','total'),(1,1000,1000,1)):
                a.plot(x,[z['metrics'][k]*scale if z['metrics'][k] is not None else np.nan for z in vv],'.-',label=policy)
        for a,t in zip(ax,['固定验证原Reward总和','请求加权完成E2E（ms）','请求加权惩罚E2E（ms）','总费用']):a.set_ylabel(t);a.grid(alpha=.2);a.legend()
        ax[-1].set_xlabel('累计训练GS');fig.suptitle(prefix+'：同一固定场景评价，无跨种子误差带')
        f=out/f'{prefix}_validation.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    for i in range(4):
        tests=[z for z in zs if z['run'].startswith(f'test.{i}.')]
        if not tests:continue
        fig,ax=plt.subplots(3,1,figsize=(13,10),sharex=True,layout='constrained')
        for z in tests:
            rows=z['rows'];x=[r['period'] for r in rows];label=z['run'].split('.')[-1]
            for a,k,s in zip(ax,('reward_raw','e2e_penalized','backlog_out'),(1,1000,1)):a.plot(x,[r[k]*s for r in rows],'.-',lw=.7,ms=1,label=label)
        for a,t in zip(ax,['独立测试原Reward','惩罚E2E（ms）','未完成请求']):a.set_ylabel(t);a.grid(alpha=.2);a.legend(ncol=5)
        ax[-1].set_xlabel('评价回合GS：24秒代表性物理窗口／2小时宏观周期');fig.suptitle(prefix+f' 场景{i}：全部原始点')
        f=out/f'{prefix}_test{i}.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    return paths

def report(root):
    root=Path(root);summary={};figures=[]
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    for arm in ('multi','mono'):
        for folder in sorted((root/arm).glob('seed*')):
            zs=light(folder);summary[arm+'/'+folder.name]=[{k:v for k,v in z.items() if k in ('run','training_gs','metrics','model_counts','counts','train','complete_episode')} for z in zs]
            figures += curves(folder,zs,arm+'_'+folder.name)
    for arm in ('multi','mono'):
        folder=root/'smoke'/arm
        if folder.exists():figures+=curves(folder,light(folder),'smoke_'+arm)
    e.write(root/'summary.json',summary)
    lines=['# Run report','', 'Raw points are unsmoothed; separate physical episodes are disconnected.', '', 'This report records execution, not mathematical convergence.', '']
    for key,rows in summary.items():
        lines += ['## '+key,'', '|Run|Reward sum|Completed E2E (s)|Penalty E2E (s)|Severe|Cost|', '|---|---:|---:|---:|---:|---:|']
        for row in rows:
            m=row['metrics'];lines.append('|'+str(row['run'])+'|'+'|'.join(str(m.get(k)) for k in ('reward_sum','task_e2e','task_penalized','severe','total'))+'|')
    lines += ['', *['![]('+str(p.relative_to(root)).replace('\\','/')+')' for p in figures]]
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return dict(figures=len(figures),groups=len(summary))
