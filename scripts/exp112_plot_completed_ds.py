"""Read-only plots of completed EXP112 D/S records; does not import training."""
from pathlib import Path
import json
import hashlib
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('runs/results/EXP112');OUT=ROOT/'plots_ds_completed'
SEEDS=(20261113,20261117)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
    'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})

def read(path,hashes):
    data=path.read_bytes();hashes[path.as_posix()]=hashlib.sha256(data).hexdigest()
    return json.loads(data)

def finish(fig,name):
    fig.tight_layout(rect=(0,.045,1,.93))
    fig.savefig(OUT/name,dpi=160,facecolor='white');plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True);hashes={};records={};values={};stats={}
    for seed in SEEDS:
        root=ROOT/f'seed{seed}/compact'
        files=[root/f'DS.base.{i:03d}.json' for i in range(630)]
        assert all(f.exists() for f in files),'Require all630 completed D/S episodes'
        records[seed]=[read(f,hashes) for f in files]
        assert all(len(z['rows'])==8 and z['true_terminal'] for z in records[seed])
        values[seed]=[read(root/f'val.DS.{i}.json',hashes) for i in (0,315,630)]
        assert len({v['user_trace_hash'] for v in values[seed]})==1
        for z in records[seed]:
            rows=z['rows'];m=z['metrics']
            assert np.isclose(sum(r['reward_raw'] for r in rows),m['reward_sum'])
            assert sum(r['requests'] for r in rows)==m['requests']
            assert np.isclose(sum(r['penalized_delay_sum'] for r in rows),m['penalized_sum'])
            assert np.isclose(sum(r['true_completed_sum'] for r in rows),m['task_completed_sum'])
        stats[seed]=dict(training_steps=5040,episodes=630,D_updates=630,S_updates=40320,
            validation=[dict(gs=i*8,Reward=z['metrics']['reward_sum'],completed_ms=1000*z['metrics']['task_e2e'],
                        penalty_ms=1000*z['metrics']['task_penalized']) for i,z in zip((0,315,630),values[seed])])
    for kind in ('reward','delay'):
        fig,axes=plt.subplots(2,1,figsize=(14,8),sharex=True)
        for ax,seed in zip(axes,SEEDS):
            for i,z in enumerate(records[seed]):
                rows=z['rows'];xs=np.arange(i*8+1,(i+1)*8+1)
                if kind=='reward':
                    ax.plot(xs,[r['reward_raw'] for r in rows],'.-',color='#235c9d',lw=.65,ms=1.65)
                else:
                    done=[r['true_completed_sum']/r['true_completed']*1000 if r['true_completed'] else np.nan for r in rows]
                    penalty=[r['penalized_delay_sum']/r['requests']*1000 if r['requests'] else np.nan for r in rows]
                    ax.plot(xs,penalty,color='#dc7232',lw=.9,alpha=.8,label='惩罚E2E' if i==0 else None)
                    ax.plot(xs,done,'.--',color='#235c9d',lw=.6,ms=1.5,label='真实完成E2E' if i==0 else None)
            ax.set_title(f'Seed{seed}  ·  630个独立8步回合  ·  D更新630次 / S更新40320次',loc='left',fontsize=12)
            ax.grid(alpha=.2);ax.margins(x=.01,y=.06)
            ax.set_ylabel('原始环境Reward' if kind=='reward' else '到达请求批次平均E2E / ms')
            if kind=='delay':ax.legend(loc='upper right',ncol=2,fontsize=9)
        axes[-1].set_xlabel('累计D/S初始训练环境步（GS）')
        title='原始Reward趋势' if kind=='reward' else '原始请求时延趋势'
        fig.suptitle('EXP112 · 两种子D/S初始训练 · '+title,fontsize=17,fontweight='bold')
        note='每个环境步一个原始点；回合重置处断线；无平滑、无删点、无截断。1GS=24秒物理窗口，代表2小时宏观需求。'
        if kind=='delay':note+='\n两种时延均按请求分子/分母计算；数值相同时曲线重合。'
        else:note+='\n这是D/S联合训练的系统Reward；S的局部阶段奖励未混入。'
        fig.text(.5,.012,note,ha='center',fontsize=9,color='#444444')
        finish(fig,'ds_base_raw_'+kind+'.png')
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for col,seed in enumerate(SEEDS):
        v=stats[seed]['validation'];xs=[r['gs'] for r in v]
        axes[0,col].plot(xs,[r['Reward'] for r in v],'o-',color='#235c9d',lw=1.6)
        axes[1,col].plot(xs,[r['penalty_ms'] for r in v],'s--',color='#dc7232',lw=1.4,label='惩罚E2E',markersize=7)
        axes[1,col].plot(xs,[r['completed_ms'] for r in v],'o-',color='#235c9d',lw=1.2,label='真实完成E2E',markersize=4)
        for row,key in ((0,'Reward'),(1,'completed_ms')):
            ax=axes[row,col]
            for x,z in zip(xs,v):ax.annotate(f"{z[key]:.2f}",(x,z[key]),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10)
            ax.margins(x=.10,y=.20);ax.grid(alpha=.2);ax.set_xticks(xs)
        axes[0,col].set_title(f'Seed{seed}',fontsize=13)
        axes[0,col].set_ylabel('168步固定评价Reward总和')
        axes[1,col].set_ylabel('全回合请求加权E2E / ms');axes[1,col].set_xlabel('累计D/S初始训练GS');axes[1,col].legend(fontsize=9)
    fig.suptitle('EXP112 · D/S固定验证学习趋势',fontsize=17,fontweight='bold')
    fig.text(.5,.012,'每种子三个检查点使用同一用户计划和请求流，固定2小时重部署；种子之间场景不同。\n每次评价168个24秒物理窗口及8秒终点结算；仅连接检查点，无平滑或误差带。',ha='center',fontsize=9,color='#444444')
    finish(fig,'ds_base_fixed_validation.png')
    # Alternating D/S phases are separate from the from-zero baseline curve.
    alt=[]
    for seed in SEEDS:
        for cycle in range(2):
            files=sorted((ROOT/f'seed{seed}/compact').glob(f'DS.alt.{cycle}.*.json'))
            if files:alt.append((seed,cycle,[read(f,hashes) for f in files]))
    if alt:
        fig,axes=plt.subplots(len(alt),2,figsize=(14,3*len(alt)),squeeze=False)
        for axs,(seed,cycle,episodes) in zip(axes,alt):
            for i,z in enumerate(episodes):
                rows=z['rows'];xs=np.arange(i*8+1,(i+1)*8+1)
                axs[0].plot(xs,[r['reward_raw'] for r in rows],'.-',lw=.8,color='#235c9d',ms=2)
                axs[1].plot(xs,[r['penalized_delay_sum']/r['requests']*1000 for r in rows],'-',lw=1,color='#dc7232')
                axs[1].plot(xs,[r['true_completed_sum']/r['true_completed']*1000 if r['true_completed'] else np.nan for r in rows],'.--',lw=.7,color='#235c9d',ms=2)
            for ax in axs:ax.set_title(f'Seed{seed} · D/S交替阶段{cycle+1} · {len(episodes)*8}GS');ax.set_xlabel('本阶段D/S训练GS');ax.grid(alpha=.2)
            axs[0].set_ylabel('原始Reward');axs[1].set_ylabel('E2E / ms（蓝：完成；橙：惩罚）')
        fig.suptitle('已完成D/S交替更新 · 原始曲线（与初始训练分开）',fontsize=15)
        fig.text(.5,.01,'8步回合重置处断线；1GS=24秒代表2宏观小时；无平滑、无删点、无裁剪。',ha='center',fontsize=9)
        finish(fig,'ds_alternating_raw.png')
    metadata=dict(at=datetime.now().astimezone().isoformat(),raw_points_per_seed=5040,summary=stats,
                  alternating=[dict(seed=s,cycle=c,gs=len(z)*8) for s,c,z in alt],source_sha256=hashes,
                  smoothing=None,removed_points=0,new_physical_gs=0,new_gradients=0)
    (OUT/'plot_sources.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(stats,ensure_ascii=False))

if __name__=='__main__':main()
