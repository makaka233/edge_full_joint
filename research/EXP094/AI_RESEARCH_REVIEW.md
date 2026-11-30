# EXP094：冻结新D/S的真实部署时机学习



状态：**running: first formal world verified at GS32; updates occur after each full world; no continuous manual polling**；更新 2026-11-30T11:32:39+08:00。

T正式训练：尚未完成；独立评价：尚未完成。

目标是在任务时延与可靠性保持的条件下减少部署变化和资源代理成本。D一次产生28×32合法布局，S逐请求阶段调度，T选择KEEP/REDEPLOY。

work060、32节点/28阶段/3500用户、Finish-PF、24秒窗口/2小时宏观步/tail8秒均沿EXP093。E2E从已采集输入的到达到最终CPU完成，不含采集与结果下行。

EXP093两seed各5040GS、630D/40320S更新，四长期世界E2E约501.53→398.84ms。D/S独立质量通过；T因持续变化更新后462.74/456.26ms超过450ms而未运行。原失败及门槛不改。EXP094依据真实动作收益开启独立阶段。



## 冻结身份、目标与预算

只读源模型：{'20261113': {'path': 'runs/results/EXP093/seed20261113/last.pt', 'sha256': '5fe8c9ee792fbc0c977a11d6bda326641696334782e07cd41b3fee0eac77b016'}, '20261117': {'path': 'runs/results/EXP093/seed20261117/last.pt', 'sha256': '7375e7f966ef5e590685b7638d5062041d7cba7df138b014e9162db430057289'}}。正式T仅Seed13新last；Seed17仅恢复诊断。S target按原冻结评价契约复制online后保持不变；不声称与训练resume target相同。

T采用54维有限时域DDQN、gamma=1、lambda=1，训练效用=-C/C0-P/P0，固定正性能项，不是1%约束的数学保证。C0/P0只读新Seed13训练日志，尺度及SHA见scales.json。

每世界T参数冻结后采集167条事实经验，再334次更新；没有在线物理反事实择优，没有强制动作、最短保持或副本下限。每槽即使KEEP也生成一个候选。

实际预算：{'attempted_gs': 235, 'completed_gs': 234, 'events': 1708220, 'tail_seconds': 8, 'gradients': 334, 'gradient_groups': {'smoke': 334}}；累计活动：{'active_seconds': 174.42755469999975, 'jobs': [{'job': 'smoke', 'seed': 0, 'status': 'complete', 'at': '2026-11-30T11:27:54+08:00', 'reserved_seconds': 7020.0, 'elapsed_seconds': 164.1315789000073, 'pid': 8152, 'end': '2026-11-30T11:30:38+08:00', 'exit_code': 0, 'reason': None}, {'job': 'train', 'seed': 0, 'status': 'running', 'at': '2026-11-30T11:31:47+08:00', 'reserved_seconds': 6845.5724453, 'elapsed_seconds': 50.04979740001727, 'pid': 33160}], 'includes_parent_overhead': True}。EXP093先前活动秒数：11814.620056900021。当前硬限制2016GS/2048梯度/2小时，且计入原12小时。

正式学习证明：None。烟测使用独立世界，334次副本更新不计正式成果。



## 独立测试：统一last，不据测试调参

|策略|完成E2E ms|惩罚E2E ms|完成P99 ms|惩罚P99 ms|截尾/drop/末残留/严重|R/变化/no-op|初始费|持有费|后续switch|总费|

|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|

尚无正式测试结果，不能以烟测替代成功结论。



## 历史新模型基线与诊断（不作为本轮新测试）

EXP093 20261113/2h: E2E=0.367467s，惩罚=0.367467s，总费=42.842040，变化=163，截尾=0，严重=0。

EXP093 20261113/24h: E2E=0.374680s，惩罚=0.374680s，总费=41.441566，变化=13，截尾=0，严重=0。

EXP093 20261113/keep: E2E=0.419002s，惩罚=0.419002s，总费=34.384749，变化=0，截尾=0，严重=0。

EXP093 20261113/stable: 48h KEEP E2E=0.388099s，R=0.384707s。

EXP093 20261113/transient: 48h KEEP E2E=0.378817s，R=0.368511s。

EXP093 20261113/persistent: 48h KEEP E2E=0.963098s，R=0.462742s。

EXP093 20261117/2h: E2E=0.420743s，惩罚=0.420743s，总费=33.722596，变化=164，截尾=0，严重=0。

EXP093 20261117/24h: E2E=1.620181s，惩罚=0.913442s，总费=33.165406，变化=13，截尾=1494，严重=8。

EXP093 20261117/keep: E2E=142.805309s，惩罚=5.779494s，总费=27.613591，变化=0，截尾=17453，严重=99。

EXP093 20261117/stable: 48h KEEP E2E=0.349451s，R=0.350618s。

EXP093 20261117/transient: 48h KEEP E2E=0.374518s，R=26.997249s。

EXP093 20261117/persistent: 48h KEEP E2E=0.699720s，R=0.456263s。

Seed17短扰动时p13重部署之后长期KEEP暴露严重风险；不能据此推断T必然失败，也不能让该诊断重新阻止已授权Seed13试验。



## p15恢复诊断：同状态一次干预后KEEP

20261113：未完成。

20261117：未完成。



## 限制、复现与证据

CU仍为合成有效算力，不能等同某款处理器GHz；RAM/SSD为每副本配额抽象，不声称真实独占镜像字节。日内形状固定、相位随机，长期驻留/相关残差沿EXP093。本轮未修改环境或成本。24s代表窗口不等于完整两小时事件重放。

原Reward沿period_mean及原费用；T效用沿任务惩罚分子与资源总费，两者分别作图。已完成任务均值、原截止惩罚均值、末尾残留各自保留。

执行：python scripts/exp094_run.py --phase all；暂停：--phase pause；退出后恢复：--phase all --resume；只重绘报告：--phase report。

模型initial/last/resume_latest本地保存；完整账本worlds/、recovery.*.json；原始components/更新update_attempts.jsonl；预算budget.json、sessions.json；协议protocol.json、尺度scales.json；轻量证据compact/。

当前源码提交：c632d397840e1908b3274651f8f4a079a7b222e7。备份凭证backup_receipt.json；源EXP093及用户已有文件不覆盖。



![smoke](../../../runs/results/EXP094/figures/smoke.png)


## Verified background launch

PID 16364; child33160; started 2026-11-30 11:31:44 Beijing. Measured ETA 11:57--12:16, with 2h cumulative hard limit. One startup check verified formal world0 at32GS. Smoke168GS/334 updates passed; smoke state is not reused as official learning.

Command: `python scripts/exp094_run.py --phase all`. Logs: `runs/results/EXP094/formal.stdout.log`, `formal.stderr.log`, `logs/train.0.log`; progress/budget: `progress.json`, `budget.json`, `sessions.json`.

Source implementation commit:1537d76; smoke archive:c632d397840e1908b3274651f8f4a079a7b222e7. Exact54-field observable audit:observation_audit.json; finite centering check:arithmetic_check.json.
