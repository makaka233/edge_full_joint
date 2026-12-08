"""Validate and summarize the matched GS0 physical placement/dispatch experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)


def plot_spike(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.2),sharex=True)
    for j,(schedule,heading) in enumerate((("cold","Frozen native cold dispatch"),("physics","Fixed physical dispatch"))):
        for arm,label,color in (("native","Original","#50677c"),("prior_free_25","Sparse, p=.25","#ad4830"),("prior_free_center25","Centered, p=.25","#27826f")):
            rr=load_rows(root/f'924_20261117_{arm}_{schedule}'/'windows.csv')
            x=[int(r["period"]) for r in rr]
            for i,k in enumerate(("reward_raw","backlog_out")):
                axes[i,j].plot(x,[float(r[k]) for r in rr],color=color,label=label,lw=1.8,marker='o',ms=2.5)
        axes[0,j].set_title(heading)
        axes[1,j].set_xlabel("Physical window")
    axes[0,0].set_ylabel("Raw reward");axes[1,0].set_ylabel("Unfinished at boundary")
    for a in axes.flat:
        a.spines[["top","right"]].set_visible(False);a.grid(axis='y',alpha=.25)
        a.set_xticks([1,4,8,12,16])
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle("GS0 on demand 924, model seed 20261117",fontsize=13)
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(root/'raw_reward_and_backlog.png',dpi=155,bbox_inches='tight');plt.close(fig)


def report(root):
    audit=read(root/'initialization.json')
    arms={'native':'native','prior_free':'bias_only','prior_free_25':'bias_only_25','prior_free_center25':'centered_25'}
    groups={}
    for c in audit['protocol']['cases']:
        for seed in audit['protocol']['seeds']:
            flow=None; groups[c,seed]={}
            for arm,identity in arms.items():
                for s in ('cold','physics'):
                    path=root/f'{c}_{seed}_{arm}_{s}'
                    meta=read(path/'summary.json'); windows=load_rows(path/'windows.csv')
                    assert len(windows)==16 and digest(path/'windows.csv')==meta['windows']
                    target=next(row for row in audit['rows'] if row['case']==c and row.get('seed')==seed and row['arm']==identity)
                    assert all(row['matrix']==target['matrix']==meta['matrix'] for row in windows)
                    keys=[(row['period'],row['requests'],row['trace'],row['external']) for row in windows]
                    if flow is None:flow=keys
                    assert flow==keys and sum(int(row['requests']) for row in windows)==meta['requests']
                    rr=np.array([float(r['reward_raw']) for r in windows])
                    assert abs(rr.mean()-meta['reward'])<1e-10
                    q=np.array([float(r['mean_ms']) for r in windows])
                    assert abs(np.average(q,weights=[int(r['requests']) for r in windows])-meta['mean_ms'])<1e-7
                    assert abs(sum(float(r['holding'])+float(r['switch']) for r in windows)-meta['fee'])<1e-8
                    entry={k:meta[k] for k in ('case','seed','placement','dispatch','requests','reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal')}
                    entry.update(replicas=target['replicas'],footprint=target['footprint'],min_reward=rr.min(),
                                 mean_worst_two_reward=np.sort(rr)[:2].mean(),peak_backlog=max(int(r['backlog_out']) for r in windows),
                                 covered_stage_regions=target['covered_stage_regions'],same_region_chain=target['full_chain_in_arrival_region'],
                                 reward_sd=float(rr.std()),physical_windows_sha256=meta['windows'])
                    groups[c,seed][arm,s]=entry
    rows=[r for g in groups.values() for r in g.values()];write_csv(root/'matched_metrics.csv',rows)
    contrasts=[]
    for (c,seed),group in groups.items():
        for after in arms:
            for s in ('cold','physics'):
                if after=='native':continue
                a,b=group['native',s],group[after,s]
                contrasts.append(dict(case=c,seed=seed,dispatch=s,placement=after,
                    **{k:b[k]-a[k] for k in ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','replicas','peak_backlog','min_reward')}))
    write_csv(root/'matched_contrasts.csv',contrasts)
    balanced=[]
    for (case,seed),g in groups.items():
        for dispatch in ('cold','physics'):
            a,b=g['prior_free_25',dispatch],g['prior_free_center25',dispatch]
            balanced.append(dict(case=case,seed=seed,dispatch=dispatch,centered_replicas=b['replicas'],
                        original_replicas=a['replicas'],**{k:b[k]-a[k] for k in ('mean_ms','reward','p99_ms','fee','min_reward','severe','censored','dropped','terminal','peak_backlog')},
                        centered_severe=b['severe'],centered_censored=b['censored'],centered_min_reward=b['min_reward'],
                        centered_peak_backlog=b['peak_backlog']))
    write_csv(root/'center25_minus_original25.csv',balanced)
    lines=['# 零训练时，部署位置来自哪里','',
           '在历史需求 923、924 的前 16 个连续窗口，分别冻结两种子、四种 D 初始化和两种 S。主比较保留同种子同一组 896 个随机单元偏置，将观测特征的初始读出置零。另一个比较还把初始正分概率从 0.5 改为 0.25。第四种在同样 p=.25 下，对初始随机矩阵逐阶段、节点双中心化，恢复原始标准差，只在初始化时应用一次。原生冷 S 的初始温度为 0.5。物理 S 用当前队列、算力、传输和剩余服务链决策，权重均为 1。T 固定保持开场布局，原生对照在相同 16 窗的实际命令也均保持。每个末窗保留真实 8 秒结算。', '',
           '| 需求 | 种子 | D | 副本数 | 覆盖的阶段×区域 / 112 | 原生冷 S 时延 / P99 (ms) | 物理 S 时延 / P99 (ms) | 原生冷 S / 物理 S 原始 Reward |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    name={'native':'原生','prior_free':'去初始读出，p=.50','prior_free_25':'去初始读出，p=.25','prior_free_center25':'双中心，p=.25'}
    for (c,seed),g in groups.items():
        for arm in arms:
            a,b=g[arm,'cold'],g[arm,'physics']
            lines.append(f'| {c} | {seed} | {name[arm]} | {a["replicas"]} | {a["covered_stage_regions"]} | {a["mean_ms"]:.2f} / {a["p99_ms"]:.2f} | {b["mean_ms"]:.2f} / {b["p99_ms"]:.2f} | {a["reward"]:.4f} / {b["reward"]:.4f} |')
    lines+=['','## 初始分数与解码','',
           '28 个阶段乘以 32 个节点共有 896 格。原生每格有独立的正态随机截距（标准差 0.75），读取观测的神经分数叠加在其上。原生终止阈值从 0 开始。解码器先保证每阶段有一个副本，再依次接纳正分且满足 RAM/SSD 容量的格子。p=.25 对全部相同随机偏置施加约 0.5059 的可学习初始阈值。', '',
           '| 需求 | 种子 | 原生正分 | 容量拒绝的正分 | 原生每阶段副本范围 | 原生读出 RMS | p=.50 仅移除读出改变的格数 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for c,seed in groups:
        a=next(y for y in audit['rows'] if y['case']==c and y.get('seed')==seed and y['arm']=='native')
        b=next(y for y in audit['rows'] if y['case']==c and y.get('seed')==seed and y['arm']=='bias_only')
        lines.append(f'| {c} | {seed} | {a["positives"]} | {a["positive_not_selected"]} | {a["min_stage_replicas"]}–{a["max_stage_replicas"]} | {a["residual_rms"]:.4f} | {b["changed_from_native"]} |')
    for null in audit['neutral'].values():
        ds=null['draws'];raw=np.array([d['positive_scores'] for d in ds]);active=np.array([d['projected_replicas'] for d in ds])
        lines+=['',f'同一资源表上另取 {len(ds)} 套独立的对称正态分数，不读任何需求、位置或时延。投影前平均 {raw.mean():.2f} 个正分格（{raw.min()}–{raw.max()}），投影后平均 {active.mean():.2f} 个副本（{active.min()}–{active.max()}）。把所有分数精确设为零时，仅执行必要覆盖并留下 {null["zero_equal_scores_replicas"]} 份。']
    lines+=['','## 双中心化对同一稀疏初始化的影响','',
        '以下各项均为双中心化减去原始稀疏矩阵；费用是 16 窗总额。', '',
        '| 需求 | 种子 | S | 副本数变化 | 时延变化 ms | 原始 Reward 变化 | 费用变化 | 严重窗变化 | 截尾变化 | 双中心后最差 Reward |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in balanced:
        lines.append(f'| {r["case"]} | {r["seed"]} | {r["dispatch"]} | {r["centered_replicas"]-r["original_replicas"]:+d} | {r["mean_ms"]:+.2f} | {r["reward"]:+.4f} | {r["fee"]:+.4f} | {r["severe"]:+d} | {r["censored"]:+d} | {r["centered_min_reward"]:.3f} |')
    lines+=['',f'32 格均在先前登记的同一批逐窗请求上实际复跑。共记录 {sum(r["severe"] for r in rows)} 个严重窗口、{sum(r["censored"] for r in rows)} 个截尾请求、{sum(r["dropped"] for r in rows)} 个丢弃请求，终止积压的最大值为 {max(r["terminal"] for r in rows)}。完整费用、最差窗、最差两窗平均、P99 和逐种子差值见 CSV。相同请求会在不同策略下重放，32 格计数汇总不能作为独立需求个数。', '',
              '本实验只测 GS0 的物理后果，不能从这里推断后续会持续上升、收敛速度或长期训练效果。']
    queue_dir=root/'queue_repeat'
    queue=read(queue_dir/'prior_free_25_verification.json')['results']
    for x in queue:
        where=x['period_of_highest_sampled_backlog']
        bottleneck=max(x['resource_details'],key=lambda r:r['largest_single_queue'])
        label=f'924_20261117_prior_free_25_{x["dispatch"]}'
        assert digest(queue_dir/label/'windows.csv')==digest(root/label/'windows.csv')==x['original_frozen_windows_sha256']
        owners=[r for r in load_rows(queue_dir/label/'resource_jobs.csv') if
                int(r['period'])==where and r['kind']==bottleneck['kind']]
        count=sum(int(r['requests']) for r in owners if int(r['service'])==9 and int(r['stage'])==26)
        assert sum(int(r['requests']) for r in owners)==bottleneck['largest_single_queue']
        x.update(hot_service=9,hot_stage=26,hot_stage_jobs=count)
    (root/'spike_resource_evidence.json').write_text(json.dumps(queue,indent=2))
    lines+=['', '## 需求 924、种子 20261117 的稀疏开局', '',
            '原生开场给服务 9 的阶段 26 配了 10 个位置，p=.25 的同种子随机矩阵只保留节点 25。单独增加的四次资源队列观察重跑与先前的逐窗结果逐字节一致，节点、链路和服务编号以 0 起。', '',
            '| 调度器 | 未完请求最多的所测窗末 | CPU / 有线 / 入网未完 | 最拥挤资源 | 该资源排队数 | 服务9阶段26占其中 |',
            '|---|---:|---:|---|---:|---:|']
    for q in queue:
        kinds=q['jobs_by_kind']; b=max(q['resource_details'],key=lambda r:r['largest_single_queue'])
        name='有线链路' if b['kind']=='wired' else 'CPU 节点'
        lines.append(f'| {q["dispatch"]} | {q["period_of_highest_sampled_backlog"]} | {kinds["cpu"]} / {kinds["wired"]} / {kinds["wireless"]} | {name} {b["resource_endpoints"]} | {b["largest_single_queue"]} | {q["hot_stage_jobs"]} |')
    repeats=root/'official_repeat'
    if repeats.is_dir() and len(list(repeats.glob('*/summary.json')))==8:
        for sub in repeats.iterdir():
            if not sub.is_dir():
                continue
            for name in ('windows.csv','summary.json'):
                assert digest(sub/name)==digest(root/sub.name/name)
        lines+=['','双中心组另外通过公开安装参数重放全部 8 格，128 个窗口及指标文件与首次直接调用共同初始化函数时逐字节一致。']
    lines+=['','![原始 Reward 与窗末积压](raw_reward_and_backlog.png)']
    fact_path=root/'count_location_factorial'/'factorial.csv'
    if fact_path.is_file():
        lines+=['','## 相同副本总数下的位置比较','',
                '仍固定需求 924、种子 20261117 和原生 GS0 冷调度器。仅在此诊断中改变分数截点以精确匹配实际可行副本总数，未使用时延或 Reward 选择阈值。阶段 26 的位置数可自由变化。', '',
                '| 初始排序 | 实际副本数 | 阶段26宿主数 | 均时延 ms | P99 ms | 总费用 | 原始 Reward | 严重窗 | 截尾请求 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in load_rows(fact_path):
            lines.append(f'| {r["ranking"]} | {r["installed_count"]} | {r["stage26_replicas"]} | {float(r["mean_ms"]):.2f} | {float(r["p99_ms"]):.2f} | {float(r["fee"]):.4f} | {float(r["reward"]):.4f} | {r["severe"]} | {r["censored"]} |')
    plot_spike(root)
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    manifest={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.json','.csv','.md','.png','.py') and p.name!='verification.json'}
    (root/'verification.json').write_text(json.dumps(dict(cells=len(rows),windows=sum(16 for _ in rows),
                matched_seed_demand_blocks=len(groups),artifacts=manifest),indent=2))
    print('Verified 32 full frozen cells and 512 matched original windows.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
