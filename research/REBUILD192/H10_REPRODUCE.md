# REBUILD192-H10 复现与证据校验

本页只记录复核及独立复现步骤。归档时未启动训练、物理仿真或评估。原始训练提交为 `80932a4753e681d7f0138d60946fc356325b014b`，公开源码以 `REBUILD192-H10` 标签和 [逐文件哈希](H10_SOURCES.json) 为准，原始提交 ID 只用于追溯。

## 1. 获取归档

[GitHub 发布页](https://github.com/makaka233/edge_full_joint/releases/tag/REBUILD192-H10) 共有 35 个自有附件，合计 3,183,130,758 字节。GitHub 自动生成的源码包另计。已有本项目检出时，保留本地工作，不要将归档覆盖到已有结果上。在干净的复现目录内从仓库根目录运行。推荐用 Git 取得标签，主程序会读取当前 Git 版本。

```powershell
git clone --branch REBUILD192-H10 --single-branch https://github.com/makaka233/edge_full_joint.git
Set-Location edge_full_joint
git rev-parse HEAD
gh release download REBUILD192-H10 --repo makaka233/edge_full_joint --dir runs/results/REBUILD192/download_H10
```

没有 GitHub CLI 时可用发布页逐项下载至同一目录。单独下载模型、曲线或表格无需解压全部文件。只复核训练曲线和评估均值时下载 records.zip 即可。所有附件名称均带 `REBUILD192-H10-` 前缀。

| 附件 | 内容 |
|---|---|
| [records.zip](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-records.zip) | 训练回合及逐更新账本、运行与队列登记、开发评估记录、失败分析、原始图表 |
| train-0001-0064.zip 至 train-1473-1536.zip | 24 个独立 ZIP，每卷 64 批。含 w00000 至 w01536 共 1,537 个检查点、6,144 个回合轨迹和 1,536 个得分文件 |
| [dev-19401000.zip](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-dev-19401000.zip)、[dev-19401100.zip](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-dev-19401100.zip)、[dev-19401200.zip](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-dev-19401200.zip) | 两组各 12 个单日系统和 8 条 28 天流的开发评估、原始轨迹和来源凭据 |
| [supplement.zip](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-supplement.zip) | 43 个补充文件，包括原 Windows x86-64 仿真 DLL 及构建说明、早期评估与曲线、问题复核和交接统计 |
| [模型](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-model-w01536.pt)、[图](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-curve.png)、[回合表](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-episodes.csv)、[评估表](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-panels.csv) | 便于单独获取的副本。模型对应 h10_quartet/w01536.pt，保留原完整检查点 |
| [files.csv](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-files.csv) | 核心 28 卷的 10,306 个文件，含所在附件、路径、大小、原始及公开副本 SHA-256 |
| [SHA256SUMS.txt](https://github.com/makaka233/edge_full_joint/releases/download/REBUILD192-H10/REBUILD192-H10-SHA256SUMS.txt) | 其余 34 个附件的 SHA-256。与 [Git 固定清单](H10_SHA256SUMS.txt) 完全相同 |

其中 10,267 个核心文件与原件逐字节相同。其余 39 个仅处理运行元数据，包括 37 份 run.json 中的入口绝对路径、队列 plan.json 中的解释器路径和进程号、events.jsonl 里的进程号。原始哈希保留在 files.csv。补充包的原生构建清单另将本机绝对路径替换为可移植路径。模型、动作、时延、失稳数据和梯度未做此类处理。

## 2. 只读校验与结果复核

下列 Python 片段使用标准库，工作目录为 Git 根目录。只读取下载的文件，验证标签内的 H10 文件和所下载的附件。不完整下载时输出缺失附件数量。完整下载时应为 0。

```python
from pathlib import Path
import hashlib, json
docs = Path('research/REBUILD192')
assets = Path('runs/results/REBUILD192/download_H10')
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
for name, expected in json.loads((docs/'H10_SOURCES.json').read_bytes()).items():
    assert digest(Path(name)) == expected, name
table = (docs/'H10_SHA256SUMS.txt').read_bytes()
manifest = assets/'REBUILD192-H10-SHA256SUMS.txt'
if manifest.is_file():
    assert table == manifest.read_bytes()
missing = []
for line in table.decode().splitlines():
    expected, name = line.split('  ', 1)
    file = assets/name
    if file.is_file():
        assert digest(file) == expected, name
    else:
        missing.append(name)
print('missing payloads', len(missing))
```

直接从记录卷计算全请求加权时延。各次评估的外源系统相同，请按 source 分开，避免混入旧对照。下面的代码同时核对回合主回报和 128 回合滑窗数。

```python
from pathlib import Path
import json, zipfile, math
root = 'runs/results/REBUILD192/'
with zipfile.ZipFile(Path(root)/'download_H10/REBUILD192-H10-records.zip') as z:
    episodes = list(map(json.loads, z.read(root+'h10_quartet/episodes.jsonl').splitlines()))
    panels = list(map(json.loads, z.read(root+'quartet_eval_1536/panels.jsonl').splitlines()))
assert len(episodes) == 6144
assert all(r['area_return'] == -r['total'] for r in episodes)
print('episodes, windows', len(episodes), len(episodes)-128+1)
for steps, checkpoints in [(12,[512,960,1000,1152,1536]),(336,[512,1000,1536])]:
    for at in checkpoints:
        rows = [r for p in panels if p['source']=='h10_quartet' and p['checkpoint']==at
                for r in p['rows'] if r['steps']==steps]
        assert len(rows) == len(set(r['index'] for r in rows)) == (24 if steps==12 else 8)
        n = sum(r['requests'] for r in rows)
        print(steps, at, n, math.fsum(r['total'] for r in rows)/n)
```

若需查看原目录或重绘，先验证下载的 ZIP，再在干净项目根目录按 ZIP 内相对路径解压。每卷可独立解压，不需要拼接分卷。目标 `runs/results/REBUILD192/` 下不得已存在对应运行结果。不要将下载物覆盖本地研究记录。全套复核需要 24 个训练卷、3 个开发评估卷、records 和 supplement。源码版本严格校验、非 H10 对照的完整历史证据另依赖原项目内部归档，不能仅凭公开的 H10 数据重新执行所有历史审计脚本。

## 3. 原环境和独立从零复现

Windows x86-64，Python 3.11.7，NumPy 2.4.6，SciPy 1.17.1，PyTorch 2.11.0，Matplotlib 3.11.1。见 [依赖清单](H10_REQUIREMENTS.txt) 和 [训练、构建及评估配置](H10_CONFIG.json)。原生仿真使用 Zig C++ 所带 Clang 19.1.7，C++17、-O3、-DNDEBUG、-shared。仿真接口优先查找项目内 `runs/results/REBUILD173/toolchain/ziglang/zig.exe`，否则使用 CXX 指定的编译器或 PATH 上的 g++。原生库按源码、编译器版本输出及选项生成指纹，路径或工具链变化可能触发重编。原 DLL 的 SHA-256 为 `423c680b726b21f4022bd49fb7b6dcf48efacb9c16ff3f1ba68bf70f79f92d54`。不要更改原始指纹来绕过检查。平台、编译和数值库差异可能影响逐位复现。

以下仅供获准独立重现实验时使用。新目录名避免覆盖历史归档。使用同一代码和编译器先从随机初始化生成全新模型，再验证该次运行的检查点。无需加载历史权重、优化器、原始训练卷或开发卷。

```powershell
python -m pip install -r research/REBUILD192/H10_REQUIREMENTS.txt
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -m training.deployment study192 quartet learn --run h10_fresh --seed 1931001 --steps 12 --pairs 2 --updates 1536 --workers 4
```

原始名字为 h10_quartet。评估时可用下面的 Python 片段按已登记的 36 项命令执行全部开发评估，仅替换解释器和运行名称。保留种子、检查点、线程数、系统数和时域。每个输出目录必须尚不存在。次序改变时应分别核算耗时。

```python
from pathlib import Path
import json, subprocess, sys
cfg = json.loads(Path('research/REBUILD192/H10_CONFIG.json').read_bytes())
assert len(cfg['validation_jobs']) == 36
for job in cfg['validation_jobs']:
    cmd = [sys.executable] + job['cmd'][1:]
    assert cmd[1:7] == ['-B','-m','training.deployment','study192','quartet','validate']
    cmd[cmd.index('--source')+1] = 'h10_fresh'
    cmd[cmd.index('--run')+1] = job['name'].replace('h10_quartet','h10_fresh',1)
    subprocess.run(cmd, check=True)
```

例如下列单条命令等价于最后一项作业，已执行整表时无需重复执行。

```powershell
python -B -m training.deployment study192 quartet validate --run h10_fresh_dev_19401200_1536 --source h10_fresh --first 19401200 --systems 8 --steps 336 --workers 2 --at 1536
```

验证器核对来源运行的 DLL 和训练文件，并从 run.json、updates.jsonl 和检查点共同恢复冻结评估对象。单独下载 .pt 适合检查归档状态。跨机器重编后的新 DLL 名称可能与历史名称不同，此时用同一次独立从零复现的输出进行配套评估。每项查看 summary.json 和逐系统 JSON，以 sum(total) / sum(requests) 汇总。所有失稳、在途和自然结清均计入。

解压原记录卷后如需重绘原图，可使用 `python -B -m research.REBUILD192.quartet_chart --through 1536 --out chart_h10_copy`。图表字体渲染可能依赖本地中文字体，提供的 PNG 为原始成果。原记录中的 Git 追溯校验及其他研究分支对照不应被替换成新运行。
