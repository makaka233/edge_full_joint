# LEGACY_DST01　重构前冷启动联合训练的首次接入

分支 `research/legacy-dst01`，当前环境基准 [7ba4760b0c274a7d34f837942da06ce1f4d5b00b](https://github.com/makaka233/edge_full_joint/tree/7ba4760b0c274a7d34f837942da06ce1f4d5b00b)。只试首个历史种子，不比较多套方案，不因首装失败重抽矩阵。暂停中的 D05 已隔离。

## 预先确定的版本和顺序

采用 [2d86f127 的实际入口](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/DST_ZERO_FRONTIER/train.py)，采用 direct-matrix、cold-outcome-ranker 与 PlannedTiming。历史 [176 GS 流程](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/COLD_START/RESEARCH_REVIEW.md) 的前 64 GS 是八个各自独立的八期 D/S 训练单元。首期从空队列和空历史开始。旧版首个 S 更新在第一期结束，首个常规 D 更新在整个八期单元结清后，第一次 D 辅助配对在 32 GS 后。前 64 GS 不执行 T。再用 32 个时机周期按原安排收集，随后才由 T 自主决策。历史 GS 只推进 24 秒，不能直接移用其时延和训练耗时。

本次按照可达阶段依次接入。先执行第一个完整八期训练单元，若顺利结清则同种子保留状态再继续后续单元，逐步接入原来的配对更新和时机训练。当前试训入口只覆盖首个单元，初始化并保留 T 与目标网络，不提前训练 T。若任一目标批在 30 秒检查点未完成数严格超过 2,500，保留现场并终止整个尝试。禁止为抵达更新点而跳过失败或改用空队列。该数是本次计算预算，不是请求超时线。

## 保持和适配

- 历史模型种子 20261113。以 [旧初始化记录](https://github.com/makaka233/edge_full_joint/blob/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c/runs/results/DST_cold_v2_4400/training/workers/paired/20261113/initial.json) 和 [原权重摘要方法](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/scripts/exp060_run.py#L55) 核对 D、S、S 目标、T、T 目标、价值基线及全部计数。随机初始化，不加载旧训练权重。初始参照存放在 [initial.json](initial.json)。
- 将旧首个 DS.0 实例的 traffic 键 3861000420 用作现版 evolving 的外生种子。population 3917176484、scene 4093173015 沿用旧版 D 高斯探索和 S 行为随机流。D 读当前环境 39 维特征，包括随存储单位调整后的归一化和仅已发生的历史。896 个分数按标准差 0.5 加噪，先覆盖后按正分和存储添加。无 CPU 硬掩码。
- S 读当前原生 24 维瞬时观测，转换为旧版 14 维特征。保留 [按请求和阶段取随机数](https://github.com/makaka233/edge_full_joint/blob/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/S_LEARNED/ranker.py) 的抽样，首期头权重为零，主机选择权重正比于 1/(1+CPU 驻留任务数)。完整 GS 结束才允许从已发生的整期流中采四段各 2 秒的原 S 辅助干预，同状态只换一次派发，等小批全部结清。主轨迹始终连续，辅助样本不计入主成绩。
- 用当前正式 V4 引擎、7,200 秒时钟、原强度和原始回报。首装按当前正式入口收持有费、无切换费。后续切换按矩阵真实差异计费。没有旧截止时间与罚时。D 的折扣信用中，跨边界仍受后续动作影响的批次以实际最后完成时刻判断。未完整结清不报告本批均值、原回报或虚构训练梯度。
- 每个检查点保存原始到达摘要、逐请求阶段的合法集合与 CPU 驻留量、实际派发、完成事件和各到达批统计。停止时单独保存矩阵和分数、原生物理快照、模型、优化器、在途请求、需求发生器与物理工作快照。工程测试用自造小数据，不能计入本次尝试。

## 复现

从根目录使用当前经验证的构建。没有本地构建时，先执行 `python -B main.py prepare --build-dir runs/results/LEGACY_DST01/build01`，后续相应替换构建目录。输出路径需尚未占用。

```powershell
$env:FAST_NATIVE_BUILD_DIR = (Resolve-Path 'runs/results/D01/build01').Path
$r = 'runs/results/LEGACY_DST01'
New-Item -ItemType Directory -Force -Path $r | Out-Null
python -B -m pytest tests/native7200/test_legacy_dst.py tests/native7200/test_formal_training_semantics.py -q --basetemp "$r/check-new" -p no:cacheprovider --junitxml "$r/tests-new.xml"
python -B main.py train --legacy-cold --output "$r/replay-new"
```

## 事后离线核对

实际执行提交为 [ab53f49b06048e31194ecfa110eba92230f411ec](https://github.com/makaka233/edge_full_joint/commit/ab53f49b06048e31194ecfa110eba92230f411ec)。首个检查点已触发停止。以下只读片段在项目根目录运行，使用本轮发布的数据，不需要启动仿真或生成新需求。原始记录在 [run01](../../runs/results/LEGACY_DST01/run01)。events 的列依次是请求编号、全局阶段、派发时刻、目的节点。offsets 定位每次派发的合法主机与当时驻留量。live_requests 是按原生 V4 的 Req 结构从停止快照中导出的全部活动请求，res 为资源编号，0–31 是 CPU，32–135 是有线，136–167 是无线。链路编号按配置边的正向和反向依次排列。运行后应得到 14,167 次派发，437、2,422、6 个在途，以及两条链路分别有 1,561 和 211 个请求存在其他路径。

CPU 下界另按服务计数计算。设服务 s 的实际到达为 n_s，可完成量为 y_s，连通阶段 i 与主机 j 的 CPU 分配量为 z_ij。最大化所有 y_s 之和，约束为 0 ≤ y_s ≤ n_s，每阶段取得总量至少为 w_i y_s，每主机分出的总量至多为 30 c_j，未部署处为零，其余分配非负。连续放宽的最优值 4,977.5395 向下取整后，从 5,571 减去它得 594。交接报告的五阶段集合也能独立证明这个界。

```python
from pathlib import Path
from hashlib import blake2b, sha256
import struct, json
import numpy as np
from simulation.native.configuration import _cpp_array

root = Path('runs/results/LEGACY_DST01/run01')
read = lambda k: json.loads((root/k).read_bytes())
m = read('manifest.json')
for file, digest in m['files'].items():
    if file not in m['archived_local_only']:
        assert sha256((root/file).read_bytes()).hexdigest() == digest
result, reg = read('result.json'), read('registration.json')
assert result['hashes'] == reg['initial']['hashes']
tape = np.load(root/'arrivals-1.npy')
logs = dict(np.load(root/'dispatch-0.npz'))
X = np.load(root/'proposal-1.npz')['layout']
live = np.load(root/'live_requests.npz')['requests']
catalog = json.loads(Path('configs/services.yaml').read_bytes())
chains = catalog['services']
hdr = Path('simulation/native/scenario.hpp').read_text()
route = _cpp_array(hdr, 'ROUTE')
length = _cpp_array(hdr, 'ROUTE_L')
def path(i,j):
    return route[i][j][:length[i][j]]

assert np.array_equal(np.sort(live['id']), np.load(root/'physical.npz')['pending_ids'])
finished = logs['completions']
assert np.array_equal(np.sort(np.r_[live['id'],finished[:,0]]),np.arange(len(tape)))
delay = (finished[:,1] - tape['t'][finished[:,0].astype(int)]).sum()
age = (30 - tape['t'][live['id']]).sum()
print('mean lower bound in seconds', (delay + age)/len(tape))
for i, (rid,k,t,node) in enumerate(logs['events']):
    rid,k = int(rid),int(k)
    r = tape[rid]
    lo,hi = logs['offsets'][i:i+2]
    hosts = logs['hosts'][lo:hi]
    count = logs['resident'][lo:hi]
    assert np.array_equal(hosts, np.flatnonzero(X[k]))
    identity = struct.pack('<qqqdqqqq', reg['seed'], reg['case']['traffic'], rid,
                           r['t'], r['user'], r['src'], r['svc'], chains[r['svc']].index(k))
    key = int.from_bytes(blake2b(identity,digest_size=8,person=b'cold-S-v1').digest(),'little')
    g = np.random.default_rng(key).gumbel(size=32).astype('f')[hosts]
    assert node == hosts[np.argmax(g-np.log1p(count))]
b = np.bincount(live['res'],minlength=168)
print('S decisions, CPU, wired, radio',len(logs['events']),b[:32].sum(),b[32:136].sum(),b[136:].sum())
for link in (35,83):
    targets = live[live['res'] == 32+link]
    alternatives = 0
    for r in targets:
        stage = chains[r['svc']][r['stage']]
        assert link in path(r['src'],r['dest'])
        alternatives += any(not {35,83}.intersection(path(r['src'],k))
                            for k in np.flatnonzero(X[stage]))
    print('link, active, alternative',link,len(targets),alternatives)
```
