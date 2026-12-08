"""Report exact static-candidate effects and retain the relaxed frontier separately."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bounds', type=Path, required=True)
    args = p.parse_args()
    root = args.output.resolve()
    layouts = load_rows(root/'layouts.csv')
    effects = load_rows(root/'marginals.csv')
    summary = json.loads((root/'summary.json').read_text())
    provenance = json.loads((root/'provenance.json').read_text())
    bound = json.loads((args.bounds/'bounds.json').read_text())
    comparison = {}
    for case in ('925','926'):
        r = bound[case]
        rows = [x for x in layouts if x['case']==case]
        ident = provenance[f'{case}/cap10.5']
        bounds_file = args.bounds/f'{case}.csv'
        assert hashlib.sha256(bounds_file.read_bytes()).hexdigest() == r['bounded_windows_sha256']
        assert r['trace']==ident['trace'] and r['external']==ident['external']
        assert r['requests']==int(rows[0]['requests'])
        reference = next(x for x in rows if x['design']=='cap10.5')
        best_reward = max(rows, key=lambda x: float(x['reward']))
        fastest = min(rows, key=lambda x: float(x['mean_ms']))
        ceiling = r['maximum_raw_reward_interval'][1]
        floor = r['minimum_mean_ms_interval'][0]
        assert ceiling>=float(best_reward['reward']) and floor<=float(fastest['mean_ms'])
        comparison[case] = dict(requests=r['requests'], matched_external=ident['external'],
                                best_raw_reward_in_family=float(best_reward['reward']), best_reward_design=best_reward['design'],
                                raw_reward_optimistic_upper=ceiling, attained_reward_over_cap10_5=float(best_reward['reward'])-float(reference['reward']),
                                max_raw_reward_improvement_over_cap10_5=ceiling-float(reference['reward']),
                                fastest_mean_ms_in_family=float(fastest['mean_ms']), fastest_design=fastest['design'],
                                mean_ms_optimistic_lower=floor,
                                attained_mean_ms_improvement_over_cap10_5=float(reference['mean_ms'])-float(fastest['mean_ms']),
                                max_mean_ms_improvement_over_cap10_5=float(reference['mean_ms'])-floor)
    (root/'physical_bounds_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    lines = ['# 物理可行部署的静态预算审计','',
             '固定相同的因果调度规则和原始价格，每条需求以同样的请求、168 个连续窗口和 8 秒尾窗结算。'
             '52040/52041 沿用此前完整的四组训练需求重演。925/926 均为此前研究已见需求，此次各补测两种高预算部署。'
             '未更新策略参数。四种布局由同一程序按初始可见需求生成，逐级包含上一级的全部副本。','',
             '| 需求 | 请求数 | 四种布局的最佳原始 Reward 对应部署 | 从 cap10.5 到最佳的实际 Reward 增量 | 四种布局的平均时延极差（ms） |',
             '|---|---:|---|---:|---:|']
    for case, s in summary.items():
        count = next(x['requests'] for x in layouts if x['case']==case)
        lines.append(f"| {case} | {count} | {s['best_measured_static']} | {s['cap10_5_to_best_reward']:+.5f} | {s['latency_span_ms']:.3f} |")
    lines.extend(['','| 需求 | 布局变动 | 新增副本 | 平均时延节省（ms） | 时延项带来的 Reward 增益 | 额外费用 / 窗 | 原始 Reward 净增量 | 盈亏平衡费率倍数 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for e in effects:
        lines.append(f"| {e['case']} | {e['lower']} → {e['higher']} | {e['extra_replicas']} | {float(e['mean_ms_saved']):.3f} | "
                     f"{float(e['raw_delay_gain']):+.5f} | {float(e['raw_fee_cost']):.5f} | {float(e['raw_reward_gain']):+.5f} | "
                     f"{float(e['break_even_all_tariff_multiplier']):.3f} |")
    lines.extend(['','原始 Reward 对窗口等权，平均时延对请求等权。费用含初始部署与 168 窗持有。盈亏平衡费率倍数为窗口平均时延目标收益除以额外窗口费用；原价为 1。重计价仅用于解释，仿真、训练及评估均使用原始价格。','',
                  '| 需求 | 布局 | 副本数 | 可再添加的物理合法槽 | 同时在本布局 cap 内的槽 | 保持覆盖、硬件且在 cap 内的一删一加 | 其中同阶段迁址 |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for x in layouts:
        lines.append(f"| {x['case']} | {x['design']} | {x['replicas']} | {x['hardware_legal_additions']} | "
                     f"{x['hardware_and_tariff_legal_additions']} | {x['hardware_and_tariff_legal_swaps']} | {x['same_stage_relocations_within_cap']} |")
    lines.extend(['', 'cap6、cap10.5、cap13.5 是静态设计器对从空状态安装后持有整期的费用上限。原环境对每节点 RAM、SSD 和阶段覆盖施加可行性约束，并把部署费用计入目标。capacity 表示该贪心删除链上首次满足硬件约束的布局。'
                  '一删一加的计数按同时改变两格的静态替代布局计算，不能解释为所有替代都能获得正收益，或在线迁移可免除费用。','',
                  '| 需求 | 已实现时延改善与全局乐观上限（相对 cap10.5，ms） | 已实现原始 Reward 改善与全局乐观上限 |',
                  '|---|---:|---:|'])
    for case,r in comparison.items():
        lines.append(f"| {case} | {r['attained_mean_ms_improvement_over_cap10_5']:.3f} 至 {r['max_mean_ms_improvement_over_cap10_5']:.3f} | "
                     f"{r['attained_reward_over_cap10_5']:.5f} 至 {r['max_raw_reward_improvement_over_cap10_5']:.5f} |")
    lines.extend(['','区间左端来自四个实际部署中分别表现最优的时延或 Reward，可由该布局实现；右端来自同请求的原始物理松弛，保留了实际入口链路拥堵，同时允许内部无竞争和每阶段任意选择主机。'
                  '四个实测部署之外的可行策略仍有可能取得更高收益。该松弛不保证存在能够达到上限的 D、S 或 T 策略。','',
                  '逐窗原始输入可按 provenance.json 的摘要与请求序列指纹复核。layouts.csv 包含每台节点资源占比的均值和峰值、费用余量、逐布局风险指标。'])
    native_rows = load_rows(root/'native_local_space.csv')
    proof = json.loads((root/'native_local_space_verification.json').read_text())
    lines.extend(['','## 实际执行的原生部署','',
                  f"在原生两个种子、四条需求 923–926、三个检查点的 {proof['physical_windows']} 个窗口，共测到 "
                  f"{proof['unique_matrices']} 个不同的实际矩阵。每个矩阵用原始节点资源表和阶段需求重算的持有费与物理账本一致。"
                  '下表给出每个检查点全部实际布局中的最小–最大个数。每项一删一加均保持阶段覆盖、RAM 与 SSD 合规、持有费不增加。','',
                  '| GS | 副本数 | 可新增物理合法槽 | 持有费不升的一删一加 | 其中同阶段迁址 |',
                  '|---:|---:|---:|---:|---:|'])
    for gs in ('0','32','704'):
        block = [r for r in native_rows if r['gs']==gs]
        entries = []
        for k in ('replicas','hardware_legal_additions','hardware_and_tariff_legal_swaps','same_stage_relocations_within_cap'):
            lo = min(float(r[k+'_min']) for r in block)
            hi = max(float(r[k+'_max']) for r in block)
            entries.append(f'{lo:.0f}–{hi:.0f}')
        lines.append('| '+' | '.join([gs,*entries])+' |')
    lines.extend(['','这些计数衡量真实布局附近的可行替代数量。要估计其中有正收益的比例，需要在相同真实需求上物理重演所抽取的替代。'])
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
