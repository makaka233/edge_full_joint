"""Redraw existing EXP093 D/S logs; no model loading or simulation."""
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('runs/results/EXP093')
OUT = ROOT / 'figures'
SEEDS = (20261113, 20261117)

def read_rows(path):
    result = []
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for line in f:
            digest.update(line)
            z = json.loads(line)
            result.append(dict(episode=z['episode'], period=z['period'], gs=z['gs'], scene=z['scene'],
                reward_raw=z['reward_raw'], requests=z['requests'], true_completed=z['true_completed'],
                true_completed_sum=z['true_completed_sum'], penalty_sum=sum(z['penalized_delays']),
                censored=z['censored'], dropped=z['drops'], trace_sha256=z['trace_sha256']))
    return result, digest.hexdigest()

def mean_delay(rows, real):
    num = sum(z['true_completed_sum' if real else 'penalty_sum'] for z in rows)
    den = sum(z['true_completed' if real else 'requests'] for z in rows)
    return 1000*num/den if den else None

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig, axes = plt.subplots(2,2,figsize=(14,8),sharex='col')
    fixed_fig, fixed_axes = plt.subplots(2,2,figsize=(14,8),sharex='col')
    saved = dict(experiment='EXP093',environment='work060',smoothing=False,excluded_points=0,
                 reward='Original reward_raw = -10 * cohort mean penalized E2E - holding - switch',
                 delay='True completed and penalized sums divided by their respective request counts',seeds={})
    for col,seed in enumerate(SEEDS):
        folder = ROOT/f'seed{seed}'
        proof = json.loads((folder/'proof.json').read_text(encoding='utf8'))
        rows,train_hash = read_rows(folder/'train.jsonl')
        assert len(rows)==proof['gs']==5040
        assert [z['gs'] for z in rows]==list(range(1,5041))
        assert all(z['gs']==(z['episode']-1)*8+z['period'] for z in rows)
        xx=[z['gs'] for z in rows]
        axes[0,col].plot(xx,[z['reward_raw'] for z in rows],color='#2366a8',lw=.55)
        axes[1,col].plot(xx,[mean_delay([z],True) for z in rows],color='#2366a8',lw=.65,label='真实完成 E2E')
        axes[1,col].plot(xx,[mean_delay([z],False) for z in rows],color='#dc7627',lw=.55,ls='--',label='惩罚 E2E')
        axes[0,col].set_title(f'种子 {seed}｜5,040 步｜D 更新630次，S 更新40,320次')
        axes[0,col].set_ylabel('原始 Reward / 环境步')
        axes[1,col].set_ylabel('该步到达请求的平均 E2E / ms')
        axes[1,col].set_xlabel('累计训练环境步（GS）')
        axes[1,col].legend()
        fixed,fixed_hash=read_rows(folder/'fixed.jsonl')
        grouped=defaultdict(list)
        for z in fixed:grouped[z['episode']].append(z)
        values=[];reference=None
        for ep,z in sorted(grouped.items()):
            trace=sorted((r['scene'],r['period'],r['trace_sha256']) for r in z)
            if reference is None:reference=trace
            assert trace==reference
            assert len(z)==32 and len({r['scene'] for r in z})==4
            values.append(dict(gs=ep*8,reward_raw_mean=float(np.mean([r['reward_raw'] for r in z])),
                completed_e2e_ms=mean_delay(z,True),penalized_e2e_ms=mean_delay(z,False),
                requests=sum(r['requests'] for r in z),completed=sum(r['true_completed'] for r in z),
                censored=sum(r['censored'] for r in z),dropped=sum(r['dropped'] for r in z)))
        fx=[v['gs'] for v in values]
        fixed_axes[0,col].plot(fx,[v['reward_raw_mean'] for v in values],'o-',color='#2366a8')
        for field,label,color,style in [('completed_e2e_ms','真实完成 E2E','#2366a8','o-'),
                                         ('penalized_e2e_ms','惩罚 E2E','#dc7627','s--')]:
            fixed_axes[1,col].plot(fx,[v[field] for v in values],style,color=color,label=label)
        fixed_axes[0,col].set_title(f'种子 {seed}｜相同4个评价场景，每场景8步')
        fixed_axes[0,col].set_ylabel('原始 Reward / 评价环境步')
        fixed_axes[1,col].set_ylabel('全部评价请求加权 E2E / ms')
        fixed_axes[1,col].set_xlabel('检查点对应累计训练环境步（GS）')
        fixed_axes[1,col].legend()
        saved['seeds'][str(seed)]=dict(proof=proof,source_sha256={'train.jsonl':train_hash,'fixed.jsonl':fixed_hash},
            training=rows,fixed=values)
    for a in [*axes.flat,*fixed_axes.flat]:
        a.grid(alpha=.2);a.set_xlim(0,5040)
    fig.suptitle('EXP093：更改为 work060 后的 D/S 联合训练原始记录\n每种子630个8步训练回合；无平滑、无删点、完整保留负峰；T未训练')
    fixed_fig.suptitle('EXP093：固定验证 Reward 与请求加权时延\n只连接7次实际测量；同一种子各检查点请求流一致；无平滑')
    for f in [fig,fixed_fig]:
        f.tight_layout(rect=(0,.035,1,.94))
        f.text(.5,.015,'每环境步24秒代表2宏观小时；原始Reward使用该步请求均值，未改成后续实验的请求总量奖励。',ha='center',fontsize=9)
    fig.savefig(OUT/'ds_joint_training_raw_reward_e2e.png',dpi=160)
    fixed_fig.savefig(OUT/'ds_joint_fixed_reward_e2e.png',dpi=160)
    plt.close('all')
    (ROOT/'ds_history_plot_data.json').write_text(json.dumps(saved,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
    note=['# EXP093 D/S 联合长训历史图','',
          '本次仅读取原日志绘图，未运行训练或仿真，未修改原实验结论。',
          '实验：work060，种子20261113与20261117；各5040环境步、630次D更新、40320次S更新；T更新0。原训练是630个8步回合。','',
          '![原始训练曲线](../../runs/results/EXP093/figures/ds_joint_training_raw_reward_e2e.png)','',
          '![固定验证曲线](../../runs/results/EXP093/figures/ds_joint_fixed_reward_e2e.png)','',
          'Reward直接使用原reward_raw，不重算为后续实验的奖励。时延使用真实完成时延和惩罚时延各自的请求分子/分母；固定验证汇总全部4场景的请求，不平均场景均值。全部原始点保留，无平滑、无删点。','',
          '源数据：seed20261113/和seed20261117/下的train.jsonl、fixed.jsonl与proof.json；绘图数值及源SHA256见runs/results/EXP093/ds_history_plot_data.json。','',
          '复现：`C:\\tool\\python\\python.exe scripts/exp093_plot_ds_history.py`。该命令仅绘图。','']
    Path('research/EXP093/TRAINING_PLOTS.md').write_text('\n'.join(note),encoding='utf8')
    print(json.dumps({s:dict(points=len(v['training']),fixed=v['fixed']) for s,v in saved['seeds'].items()},ensure_ascii=False))

if __name__=='__main__':main()
