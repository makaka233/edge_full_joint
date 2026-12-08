"""Rebuild the deployment study figures and offline report from its measured tables."""
import argparse
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.FACTUAL_DST.summarize import episode_rows

ROOTS = {"native": "factual_dst/native", "neutral": "prior_free_joint176", "sparser": "prior_free_sparse",
         "centered": "prior_free_centered", "return_credit": "prior_free_return", "return_small": "prior_free_return_small"}
LABELS = {"native": "Original", "neutral": "Unguided 50%", "sparser": "Unguided 25%",
          "centered": "Centered 25%", "return_credit": "Return credit 0.60", "return_small": "Return credit 0.20"}
COLORS = dict(zip(ROOTS, ["#626e7b", "#217489", "#974c28", "#7349a3", "#087955", "#3959ac"]))
SEEDS = (20261113, 20261117)


def training_table(working):
    records = []
    for arm, folder in ROOTS.items():
        last = 176 if arm in ("native", "neutral") else 64
        for seed in SEEDS:
            part = []
            for subdir in ("training", "training/continuous"):
                path = working / folder / subdir / "episodes/paired" / str(seed) / "training"
                if arm == "neutral" and subdir == "training/continuous" and not (path / "t_000.json").is_file():
                    receipt = json.loads((working / folder / f"recovery_{seed}.json").read_bytes())
                    if not receipt["complete_repeat"]:
                        raise ValueError("Incomplete recovery of the frozen suffix")
                    path = working / folder / "retry" / subdir / "episodes/paired" / str(seed) / "training"
                part.extend(episode_rows(path, seed, arm, last))
            if sorted(row["training_gs"] for row in part) != list(range(1, last + 1)):
                raise ValueError(f"Incomplete or duplicated training clock in {arm} {seed}")
            records.extend(part)
    data = pd.DataFrame(records).sort_values(["arm", "seed", "training_gs"])
    if (data.groupby(["seed", "training_gs"])[["phase", "case_id", "period", "requests"]].nunique() > 1).any().any():
        raise ValueError("Training contexts differ between comparison arms")
    return data


def figures(data, out):
    reward = pd.read_csv(data / "training.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), layout="constrained", sharey="row")
    for col, seed in enumerate(SEEDS):
        for row, arms in enumerate((("native", "neutral"), ("sparser", "centered", "return_credit", "return_small"))):
            ax = axes[row, col]
            for arm in arms:
                group = reward[(reward.arm == arm) & (reward.seed == seed)]
                ax.plot(group.training_gs, group.raw_reward, lw=1.1, label=LABELS[arm], color=COLORS[arm], alpha=.84)
            ax.set_title(f"Seed {seed}  |  {'original schedule' if row == 0 else 'sparse starts'}", loc="left", fontsize=11)
            if row == 0:
                for gs in [64, 96]:
                    ax.axvline(gs, lw=.7, color="#586069", ls=":")
            ax.set_xlabel("Global training window")
            if col == 0:
                ax.set_ylabel("Raw training reward")
            ax.grid(axis="y", alpha=.2)
            ax.legend(loc="best", frameon=False, fontsize=8, ncols=2)
    fig.suptitle("Every measured main training window • no smoothing", fontsize=14)
    fig.savefig(out / "deployment-raw-reward.png", dpi=170)
    plt.close(fig)

    frozen = pd.read_csv(data / "fresh.csv")
    cross = pd.read_csv(data / "swaps.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, case in zip(axes[:2], (927, 928)):
        selection = frozen[(frozen.dispatch == "physical") & (frozen.case == case)]
        for arm in ("native", "neutral", "sparser"):
            sample = selection[selection.source == arm]
            for seed in SEEDS:
                pts = sample[sample.seed == seed].sort_values("gs")
                ax.plot(pts.gs, pts.mean_ms, lw=.75, color=COLORS[arm], alpha=.32)
            means = sample.groupby("gs").mean_ms.mean()
            ax.plot(means.index, means, marker="o", lw=2, label=LABELS[arm], color=COLORS[arm])
        ax.set(xticks=[0, 32, 64], xlabel="D checkpoint (GS)", ylabel="Penalized latency (ms)")
        ax.set_title(f"Demand {case} • fixed scheduler", fontsize=11)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    ax = axes[2]
    cross = cross[cross.metric == "mean_ms"].sort_values(["case", "seed"])
    points = np.arange(len(cross))
    ax.bar(points - .18, cross.D_order_average, width=.36, color="#217489", label="D")
    ax.bar(points + .18, cross.S_order_average, width=.36, color="#b87336", label="S")
    ax.axhline(0, color="#586069", lw=.6)
    ax.set_xticks(points, [f"{int(r.case)} · {int(r.seed)%100}" for r in cross.itertuples()])
    ax.set(ylabel="Latency reduction (ms)", xlabel="Demand · seed suffix")
    ax.set_title("Centered 25% • swap D and S", fontsize=11)
    ax.legend(frameon=False)
    fig.savefig(out / "deployment-fixed-effects.png", dpi=170)
    plt.close(fig)

    traces = pd.read_csv(data / "reward_traces.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 5.4), sharex=True, layout="constrained")
    for col, case in enumerate((923, 924)):
        for row, seed in enumerate(SEEDS):
            ax = axes[row, col]
            points = traces[(traces.case == case) & (traces.seed == seed)]
            for arm in ("native", "neutral"):
                pts = points[points.arm == arm].sort_values("period")
                if list(pts.period) != list(range(1, 169)):
                    raise ValueError("Missing frozen reward window")
                ax.plot(pts.period, pts.reward_raw, color=COLORS[arm], label=LABELS[arm], lw=1.05)
            ax.set_title(f"Demand {case} · seed {seed}", loc="left", fontsize=11)
            ax.set_xlabel("Physical window")
            if col == 0:
                ax.set_ylabel("Raw frozen reward")
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Same 168 windows and arrivals · policies frozen at GS 176", fontsize=14)
    fig.savefig(out / "deployment-frozen-waves.png", dpi=165)
    plt.close(fig)


def show(frame, names):
    return frame[list(names)].rename(columns=names).to_html(index=False, border=0, classes="data",
                                                           float_format=lambda v: f"{v:,.3f}")


def document(data, out):
    factor = pd.read_csv(data / "factorial.csv")
    fresh = pd.read_csv(data / "fresh.csv")
    center = pd.read_csv(data / "centered.csv")
    returns = pd.read_csv(data / "return.csv")
    swaps = pd.read_csv(data / "swaps.csv")
    same_count = pd.read_csv(data / "matched_count.csv")
    small_count = pd.read_csv(data / "small_matched_count.csv")
    small = pd.read_csv(data / "small.csv")
    small_credit = json.loads((data / "small_credit.json").read_bytes())
    small_fits = [fit for rec in small_credit.values() for fit in rec["fits"]]
    wave = pd.read_csv(data / "reward_variation.csv")
    adapt = pd.read_csv(data / "joint176.csv")
    credit = json.loads((data / "credit_verification.json").read_bytes())
    fits = [fit for rec in credit.values() for fit in rec["fits"]]
    joint = returns[returns.dispatch == "joint"].set_index(["case", "seed", "method"])
    metrics = ["reward", "mean_ms", "fee", "severe", "censored", "dropped", "terminal"]
    treatment = joint.xs("return_credit", level="method")[metrics]
    improvement = treatment - joint.xs("centered", level="method")[metrics]
    versus_original = treatment - joint.xs("original", level="method")[metrics]
    passes = ((versus_original.reward > 0) & (versus_original.mean_ms <= 0)
              & (versus_original[metrics[3:]] <= 0).all(axis=1)).sum()
    mean = lambda d, keys: d.groupby(keys, as_index=False).agg(
        reward=("reward", "mean"), mean_ms=("mean_ms", "mean"), fee=("fee", "mean"),
        severe=("severe", "sum"), censored=("censored", "sum"), dropped=("dropped", "sum"), terminal=("terminal", "sum"))
    labels = {"case":"需求","method":"方案","source":"方案","seed":"种子","reward":"原始 Reward","mean_ms":"惩罚时延 ms",
              "fee":"总费用","severe":"严重窗","censored":"截尾","dropped":"丢弃","terminal":"末端积压"}
    def image(name, alt):
        payload = base64.b64encode((out / name).read_bytes()).decode()
        return f'<img alt="{alt}" src="data:image/png;base64,{payload}">'
    def frozen_table(frame, keys):
        table = mean(frame, keys)
        return show(table, {k:labels[k] for k in keys + ["reward","mean_ms","fee","severe","censored","dropped","terminal"]})
    physical = returns[returns.dispatch == "physical"].set_index(["case", "seed", "method"])
    d_gain = physical.xs("centered", level="method").mean_ms - physical.xs("return_credit", level="method").mean_ms
    delay_gain = -improvement.mean_ms
    ms_swaps = swaps[swaps.metric == "mean_ms"]
    start_safety = center.loc[(center.source == "centered") & (center.gs == 0)]
    follow = small.set_index(["case", "seed", "dispatch"])[metrics]
    ctrl = returns.set_index(["case", "seed", "dispatch", "method"])[metrics]
    follow_orig = (follow - ctrl.xs("original", level="method")).reset_index()
    follow_center = (follow - ctrl.xs("centered", level="method")).reset_index()
    final = follow_orig[follow_orig.dispatch=="joint"]
    small_pass = (final.reward.gt(0) & final.mean_ms.le(0) & final[metrics[3:]].le(0).all(axis=1)).sum()
    sections = [
        "<h1>部署位置能决定时延，训练能否找到好位置？</h1>",
        f"<p>六种配置，两个模型种子。保留原冷启动调度器、硬件、路由、费用与截止结算。比较的是同请求的原始 Reward 和逐请求惩罚时延。改变 D 信用的候选在 931/932 联合推理对原生的四组配对中，通过目标的有 <b>{passes}/4</b> 组（扰动 0.60）。缩小扰动到 0.20 后为 <b>{small_pass}/4</b> 组。第五阶段未启动。</p>",
        "<h2>初始环境由什么决定</h2><p>原生 D 给 28×32 个位置分别采样随机分数，停止阈值从零开始。部署解码先满足每阶段有一份，再按分数安装正分且放得下的副本。128 组无需任何需求信息的随机分数平均产生 447.45 个正分，投影后平均安装 417.32 份。923/924 原生两种子实际开局为 400–415 份，此前审查中出现的 526–535 份属于另一条固定物理策略。仅清除初始观测读出，开场只改了 1–10 格。</p>",
        "<p>新 D 使用 896 个可学习分数和可学习停止阈值，取消七个指定特征方向和原先 T→D 的辅助更新。名义正分率 25% 只在创建模型时设一次阈值。中心化只在此时消去同一随机矩阵的阶段与主机均值偏差，恢复原标准差。部署仍可随训练扩张或收缩，节点和每阶段副本数均可自由变化。RAM、SSD 和至少一份服务覆盖维持可执行性，CPU 和链路积压仍由模拟器结算。</p>",
        "<h2>同副本数改变位置，能否消除已知尖峰</h2><p>需求 924、种子 20261117、同一个原生冷 S 和 9,597 个请求。两条对角线为实际初始化，另外两组只调截点以匹配副本数。原排序 201 份时，窗 11 有 366 个请求积在同一条有线链路，286 个正前往阶段 26。改变排序也改变了其他阶段，不能把全部差异单独归给阶段 26。相同数量下费用仍可能不同。</p>",
        show(factor, {"ranking":"排序","installed_count":"副本","stage26_replicas":"阶段26宿主","mean_ms":"惩罚时延 ms","p99_ms":"P99 ms","fee":"总费用","severe":"严重窗","censored":"截尾"}),
        "<h2>先固定调度器，再交换部署器与调度器</h2>",
        image("deployment-fixed-effects.png","固定调度器的部署曲线及交换归因"),
        "<p>左两图的淡线为各训练种子，粗线为两种子平均。16 个窗使用同一因果调度器并保持首张部署。右图交换中心化 25% 候选的 D0/D64、S0/S64，T 固定 KEEP。下表按两条替换顺序取平均分配交互，正值代表降低时延。每个种子单独报告。换 S 包含反事实打分学习和冷启动采样温度由 0.5 降到 0 的共同影响。</p>",
        show(swaps[swaps.metric=="mean_ms"], {"case":"需求","seed":"种子","D_given_S0":"冷 S 下换 D / ms","D_given_S64":"熟练 S 下换 D / ms","D_order_average":"D 均分 / ms","S_order_average":"S 均分 / ms","total_gain":"总降幅 / ms"}),
        f"<p>稀疏开局并消去随机初始偏置后，固定的 923/924 四组交换平均降低时延 {ms_swaps.total_gain.mean():.2f} ms。两种顺序均分交互，D 的贡献为 {ms_swaps.D_order_average.mean():+.2f} ms，S 为 {ms_swaps.S_order_average.mean():+.2f} ms。64 GS 的 D 换到已经训练的 S 上，{int((ms_swaps.D_given_S64 < 0).sum())}/4 组时延增加。</p>",
        "<h2>从零训练的逐窗原始 Reward</h2>",
        image("deployment-raw-reward.png","各训练种子的未平滑、未裁剪原始奖励"),
        "<p>上排原生与撤引导 50% 跑至 176 GS。虚线位于 64 和 96 GS，区别短 D/S 回合、T 连续段的初期和正式更新 T 的后段。下排四种较稀疏配置跑至 64 GS，每种子原生 D 更新 8 次、S 更新 512 次，T 尚未更新。每条线仅对应一个训练种子。所有尖峰保留；辅助训练分支单列。</p>",
        "<h2>保留的完整新需求检验</h2><p>每条需求先按请求加权计算各模型的平均时延，再对两个模型种子等权汇总。原始 Reward 取窗均值，费用列是每次完整轨迹总额的种子均值，风险列为两次重放的计数之和。严重窗的预设阈值为原始 Reward ≤ −20。</p>",
        "<p>表中 native / original 是原生方案，neutral 为撤引导并保留 50% 名义正分率，sparser 为撤引导并以 25% 启动，centered 在相同 25% 开局上增加一次中心化。return_credit 与 return_small 分别使用 0.60、0.20 的配对回报扰动。physical 表示固定同一物理调度器并保持首张部署，joint 表示正常联合推理。</p>",
        "<h3>927/928，64 GS 后实际联合推理 168 窗</h3>",
        frozen_table(fresh[fresh.dispatch=="joint"],["case","source"]),
        "<h3>929/930，开局与训练后的中心化检验</h3><p>在查看两条需求结果前指定比较。开局使用 16 窗，每个 64 GS 完整轨迹为 168 窗。其他 16 窗配对详见原表。</p>",
        frozen_table(center[center.gs==0],["case","source"]), frozen_table(center[center.periods==168],["case","source"]),
        f"<p>中心化候选在 929/930 的两个种子、共四个 16 窗开局中有 {int(start_safety.severe.sum())} 个严重窗、{int(start_safety.censored.sum())} 个截尾请求。表中还能看到在相同训练预算下降低初始冗余的时延代价。</p>",
        "<h3>931/932，64 GS 后固定同一强调度器，保持首张部署 168 窗</h3>",
        frozen_table(returns[returns.dispatch=="physical"],["case","method"]),
        "<h3>931/932，64 GS 后实际联合推理 168 窗</h3>", frozen_table(returns[returns.dispatch=="joint"],["case","method"]),
        "<p><b>重要失败轨迹</b>。需求 932、种子 20261113，采用中心化但没有额外回报更新的 D 在全长联合推理中，106 到 140 窗连续触发 35 个严重窗，24,278 个请求在截止时截尾，最差 Reward −297.01，窗末积压峰值 7,976。单纯修复 GS0 的随机开局仍不足以保证长期运行。0.60 配对回报更新与原生对照在同一需求、同一种子均为零严重窗、零截尾。这个单一失败会明显抬高候选间的联合平均时延差，固定同一 S 的对照更适合判断 D 的边际贡献。</p>",
        "<p>以下是新增回报信用减去相同中心化对照的联合差值。两臂只在是否启用新 D 更新及其后果上有区别。附带原算法的逐种子比较在后表。二者使用的额外仿真量有差别。</p>",
        show(improvement.reset_index(), {k:labels[k] for k in ["case","seed"]+metrics}),
        "<p>新增回报信用减去原算法。</p>",show(versus_original.reset_index(),{k:labels[k] for k in ["case","seed"]+metrics}),
        f"<p>固定同一 S 和首张 D 布局，新增 D 回报更新相对相同初始化、关闭该更新的对照，在 {int((d_gain>0).sum())}/4 组降低时延，四组降幅为 {d_gain.min():+.2f} 到 {d_gain.max():+.2f} ms。联合推理相对同一对照的时延降幅为 {delay_gain.min():+.2f} 到 {delay_gain.max():+.2f} ms。相对原算法同时改善 Reward、时延且没有新增四项风险的组数为 {int(passes)}/4。</p>",
        "<h3>把副本总数配平后，仍有多少布局收益</h3><p>机制诊断在主比较之后登记。对每个 0.60 模型的 64 GS 部署，用同种子中心化 GS0 的位置排序，仅调整分数截点匹配实际副本总数，锁定两张矩阵后再评估。固定物理 S 和开场布局，比较 931/932 前 16 个真实窗；表中差值为训练布局减去初始排序。每阶段的分配、宿主选择以及费用均可不同。</p>",
        show(same_count, {"case":"需求","seed":"种子","trained_count":"训练布局份数","matched_count":"初始排序份数","different_cells":"不同矩阵格","delta_mean_ms":"时延差 ms","delta_p99_ms":"P99差 ms","delta_reward":"Reward差","delta_fee":"费用差"}),
        "<h2>额外采样的成本与风险</h2>",
        f"<p>每个种子在 32、64 GS 各进行一次 D 更新。每次用两个训练开场和七个随机正交方向，用两窗真实回报差更新 11 个观测的读出与停止阈值。两种子合计 {sum(f['pairs'] for f in fits)} 对正负布局、额外运行 {sum(f['physical_windows'] for f in fits)} 个物理窗（含前缀）。去除同一开场的复用后，实际结算分支共 {sum(f['auxiliary_unique_settled_windows'] for f in fits)} 窗，其中 {sum(f['auxiliary_settled_severe'] for f in fits)} 个严重窗，最差为 {min(f['auxiliary_settled_worst_reward'] for f in fits):.2f}。两种子主训练轨迹合计 {sum(r['main_severe'] for r in credit.values())} 个严重窗、{sum(r['main_censored'] for r in credit.values())} 个截尾。辅助分支的拥塞同样是真实模拟结果。</p>",
        "<h3>同一方向缩小扰动幅度</h3><p>首次 32 GS 更新时，保持同一模型、训练开场和方向，把扰动从 0.60 缩小到 0.20。两种子合计 112 个分支结算窗，严重窗由 6 降到 0，最差 Reward 从 −152.87 改为 −6.40。28 对仍全部产生非零回报差，26 对方向符号一致，绝对回报差中位数从 0.616 缩小到 0.214。这一比较只重放第一次更新。</p>",
        f"<p>随后按同一 64 GS 日程重新训练两种子，两个更新时点都采用 0.20。主轨迹严重窗 {sum(rec['main_severe'] for rec in small_credit.values())}/128、截尾 {sum(rec['main_censored'] for rec in small_credit.values())}。实际额外投入 {sum(f['physical_windows'] for f in small_fits)} 个物理窗，{sum(f['auxiliary_unique_settled_windows'] for f in small_fits)} 个独立结算分支窗中有 {sum(f['auxiliary_settled_severe'] for f in small_fits)} 个严重窗、{sum(f['auxiliary_censored'] for f in small_fits)} 个截尾，最差 Reward 为 {min(f['auxiliary_settled_worst_reward'] for f in small_fits):.2f}。以下八组复用 931/932 验证口径，属于同一测试集上的后续比较。相对原算法，联合推理通过事先目标的有 {small_pass}/4 组。</p>",
        show(small,{"case":"需求","seed":"种子","dispatch":"S/T 模式","opening_replicas":"开场份数","mean_ms":"时延 ms","fee":"费用","reward":"Reward","severe":"严重窗","censored":"截尾"}),
        "<p>0.20 配置也重复了四组 16 窗同副本数检验。相同副本数由初始排序截点匹配，费用、主机和每阶段数量均可不同。差值为训练布局减去初始排序。</p>",
        show(small_count, {"case":"需求","seed":"种子","trained_count":"训练布局份数","matched_count":"初始排序份数","different_cells":"不同矩阵格","delta_mean_ms":"时延差 ms","delta_p99_ms":"P99差 ms","delta_reward":"Reward差","delta_fee":"费用差"}),
        "<p>0.20 与裸中心化基线逐项相减。</p>",
        show(follow_center,{"case":"需求","seed":"种子","dispatch":"S/T 模式","mean_ms":"时延差 ms","fee":"费用差","reward":"Reward差"}),
        "<h2>给 T 更新机会后与共同环境波动</h2><p>以下为历史需求上的 168 窗冻结比较。固定策略跨窗仍经历到达、需求构成与网络条件变化。相同请求下两模型 Reward 的相关系数与配对差的标准差可度量共同起伏；这些量无法单独给出环境的因果方差占比。</p>",
        image("deployment-frozen-waves.png","相同需求下冻结策略的逐窗 Reward"),
        show(adapt, {"seed":"种子","case":"需求","gs":"GS","reward":"Reward 差","mean_ms":"时延差 ms","fee":"费用差","severe":"严重窗差"}),
        show(wave[wave.comparison=="arms_at_same_checkpoint"], {"seed":"种子","case":"需求","first":"原生检查点","second":"候选检查点","raw_pearson":"相关系数","first_raw_sd":"原生标准差","second_raw_sd":"候选标准差","paired_delta_sd":"配对差标准差"}),
        "<p>一次种子 20261117 的 176 GS 运行在训练后冻结结算时被系统终止。串行重演复现各登记检查点、原先已记录的同请求轨迹，并完成全部 96 个冻结后续窗。本报告按一个种子统计，重演未增加样本量。撤引导 50% 与原生对照都实际更新了 T；两种 25% 回报辅助配置只检验到 64 GS。</p>",
        "<h2>如何使用本次结果</h2><p>保留中心化为独立的稀疏开局选项。用同一成熟 S、同一 T 决策、同一需求和相当的持有成本比较布局，再判断新增 D 信用。用整条需求的配对结果判定部署训练，用逐窗原始 Reward 同时观察拥塞。供复核的资料含运行入口、协议、检查点、匹配指纹、费用、真实请求结算与失败轨迹；以上探索只有两个训练种子。</p>"
    ]
    css = "body{margin:40px auto;max-width:1130px;padding:0 24px 60px;font:16px/1.65 system-ui,sans-serif;color:#182f3c}h1{font-size:2.1rem}h2{margin-top:2em;border-bottom:2px solid #28776f}h3{margin-top:1.6em}img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:.84em;display:block;overflow-x:auto}th,td{white-space:nowrap;padding:5px 10px;border-bottom:1px solid #d5e1e3;text-align:right}th{background:#eff5f4}tr:nth-child(even){background:#f8fbfa}p{max-width:97ch}"
    html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>部署自主决策与训练检验</title><style>' + css + '</style><main>' + "\n".join(sections) + "</main></html>"
    (out / "deployment-authority.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--training-root",type=Path)
    args=parser.parse_args()
    args.data.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.training_root:
        training_table(args.training_root).to_csv(args.data / "training.csv",index=False)
    figures(args.data,args.out)
    document(args.data,args.out)
