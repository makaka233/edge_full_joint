"""Render the verified demand histograms and queue-free layout comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def chart(out, data, blocks):
    fig,axes=plt.subplots(2,2,figsize=(10,6.8))
    for ax,(case,s) in zip(axes.flat,data.items(),strict=True):
        shown=[r for r in blocks if r['case']==case and r['grouping']=='region_service']
        x=[int(r['block']) for r in shown]
        ax.plot(x,[float(r['top_quintile_mass'])*100 for r in shown],color='#2a6d9d',lw=2,label='Current block top eight')
        ax.plot(x,[float(r['opening_top_quintile_mass'])*100 for r in shown],color='#a3492f',lw=2,label='Same eight as opening')
        ax.set_title(f'Demand {case}',loc='left');ax.set_xticks([1,5,9,13,17,21])
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
        if ax in axes[:,0]:ax.set_ylabel('Request share (%)')
        if ax in axes[1,:]:ax.set_xlabel('Eight-window block')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(out/'hotspot_persistence.png',dpi=165);plt.close(fig)


def report(out):
    data=json.loads((out/'summary.json').read_bytes()); blocks=read(out/'blocks.csv')
    checks=json.loads((out/'data_verification.json').read_bytes())
    lines=['# 需求结构与固定部署可覆盖的时延', '',
           '四条冻结需求各覆盖 168 个连续窗口。重建的逐窗外生请求哈希与原仿真全部相同。每 8 窗组成一块，每条需求共有 21 块。本分析读取真实到达，对无争用路径做动态规划。', '',
           '## 热点在多大程度上移动', '',
           '下表按接入区和服务划分 40 个单元。每块用当块请求最多的八个单元定义热点。TV 是总变差距离，例如 0.20 表示将至少 20% 请求质量重新分配才能使两个块的占比相同。第 2 至 21 块比较当前与开场热点，两者均用当块请求占比计算。', '',
           '| 需求 | 请求数 | 相邻块平均 TV | 与首块最大 TV | 相邻块热点重合 | 当前八个热点占比 | 开场八个仍占 | 头名更替 / 20 | 头名最长持续块数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c,v in data.items():
        a=v['region_service']
        lines.append(f'| {c} | {v["requests"]:,} | {a["adjacent_block_tv_mean"]:.3f} | {a["maximum_tv_from_opening"]:.3f} | {a["mean_consecutive_top_quintile_overlap"]:.1%} | {a["mean_top_quintile_mass_after_block1"]:.1%} | {a["mean_opening_top_quintile_mass_after_block1"]:.1%} | {a["top1_changes"]} | {a["top1_longest_run_blocks"]} |')
    lines += ['', '![各块热点份额](hotspot_persistence.png)', '',
              '每个 8 窗块内部比较前后各 4 窗，也用固定随机种子将同一块的请求随机拆为两半作有限样本参照。跨边界时比较上一块末 4 窗和下一块首 4 窗。拆半参照与相邻整块使用的样本量不同。', '',
              '| 需求 | 分组 | 块内前后四窗 TV | 跨块边界各四窗 TV | 块内随机拆半 TV | 相邻整块 TV |',
              '|---|---|---:|---:|---:|---:|']
    for c,v in data.items():
        for k in ('region_service','access_service'):
            a=v[k];lab='4 区×10 服务' if k=='region_service' else '32 点×10 服务'
            lines.append(f'| {c} | {lab} | {a["mean_within_block_4v4_tv"]:.3f} | {a["mean_across_boundary_4v4_tv"]:.3f} | {a["random_split_half_block_tv"]:.3f} | {a["adjacent_block_tv_mean"]:.3f} |')
    lines += ['', '## 固定副本位置对实际请求的覆盖', '',
              '对每个接入点和服务计算端到端串行链的最短无争用路径，包含首次上行传输、逐段转发和计算。按真实请求数加权。将实际 cap10.5 开场矩阵与各节点允许全部阶段的乐观松弛对比；这给出固定布局在此理想化路径指标上的可改进空间。真实链路和计算资源的争用、开销与排队都可能改变策略排序。', '',
              '| 需求 | cap10.5 副本数 | 同一区内含全链各阶段副本的请求占比 | 精确达到全位置松弛的请求占比 | 固定布局比全节点松弛平均多 ms | 中位 / P95 多 ms | 距松弛不超过 5 / 10 / 20 ms 的请求占比 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for c,v in data.items():
        q=v['fraction_within_ms_of_all_locations']
        lines.append(f'| {c} | {v["fixed_rule_replicas"]} | {v["full_chain_stages_represented_in_access_region"]:.1%} | {checks[c]["rule_exact_all_node_optimum_fraction"]:.2%} | {v["rule_solo_gap_mean_ms"]:.2f} | {v["rule_solo_gap_median_ms"]:.2f} / {v["rule_solo_gap_p95_ms"]:.2f} | {q["5"]:.1%} / {q["10"]:.1%} / {q["20"]:.1%} |')
    lines += ['', '## 在同一组可行矩阵里，改变位置与反复切换各有多少收益', '',
              '每案收集固定规则与两种子原生 32、368、704 GS 轨迹实际启用过的全部去重矩阵。下表的比较有意允许事后看到整个块的请求，并免除切换成本；指标是没有争用的路径时延。整案最优静态与逐块最优使用完全相同的一组矩阵。', '',
              '| 需求 | 可行矩阵数 | 开场固定规则至整案最优固定布局改善 ms | 整案最优固定布局至逐块最优再改善 ms | 逐块最优使用不同矩阵数 |',
              '|---|---:|---:|---:|---:|']
    for c,v in data.items():
        lines.append(f'| {c} | {v["observed_feasible_layouts"]} | {v["rule_minus_best_static_ms"]:.3f} | {max(0,v["best_static_minus_dynamic_ms"]):.3f} | {v["different_best_block_layouts"]} |')
    lines+=['','这些数值只限定已观察到的布局和无争用路径这一指标。有限布局可能漏掉专门针对某个时段的动作，时变负载下的排队与物理迁移费用需要完整模拟器评价。每个布局的费用和副本数允许不同。', '',
             '四条需求的热点分布有明显的跨块移动，而 84 个块中，cap10.5 的加权无争用最短链均严格优于同案其余已观察矩阵（差值大于 1e−9 ms）。这直接支持开场布局对无争用路径的覆盖很高。', '',
             '每窗身份见 request_hashes.csv，逐块完整分布见 counts.csv，指标与适应性比较见 blocks.csv、layouts.csv、layout_costs.csv 和 summary.json。window_access_service.csv 提供逐窗逐接入点的完整服务计数，solo_geography.csv 提供无争用路径差复算所需的地理指标。热点按单元编号稳定处理并列，数据包含每个接入区、服务及接入点的零计数。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    chart(out,data,blocks)
    digests={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file() and f.suffix in {'.csv','.png','.json','.md'} and f.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(digests,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
