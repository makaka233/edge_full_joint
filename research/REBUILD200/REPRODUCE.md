# REBUILD200 复现步骤

在项目根目录沿用单一源码工作区，按下列版本分辨结果。运行本轮不需要训练框架、历史权重或历史物理输出。准备 Python、NumPy、SciPy、pytest 和 Zig 0.13.0。以下命令使用 PowerShell，调用的 Zig 路径仅指本地编译器。复现选用新的 label，程序拒绝覆盖已有单元。

```powershell
$base=New-Item -ItemType Directory -Force runs/results/REBUILD200
$cc=Resolve-Path runs/results/REBUILD199/compiler/ziglang/zig.exe
$env:ZIG_GLOBAL_CACHE_DIR="$base/zig_cache"
$env:ZIG_LOCAL_CACHE_DIR="$base/zig_local"
$env:TEMP=$base
$env:TMP=$base
& $cc c++ -O3 -std=c++17 -DREBUILD200 -shared simulation/edge199.cpp -o "$base/physical200.dll"
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
python -B -m pytest tests/test_physical200.py -q -p no:cacheprovider
$dev=1994101..1994108
$d=2004101..2004108
python -B -m training.deployment physical200 --label development --hours 4 --seeds @dev --arms balance plus chain coupled --jobs 6
python -B -m training.deployment physical200 --label day --hours 24 --seeds @d --arms chain coupled plus balance split prefix adaptive --jobs 6
python -B -m training.deployment physical200 --profile mixed200 --label paired --hours 4 --seeds @dev --arms balance plus chain coupled --jobs 5
python -B -m training.deployment physical200 --profile corpus200 --label corpus --hours 4 --seeds @dev --arms chain coupled --jobs 3
$valid=2005101..2005108
python -B -m training.deployment physical200 --profile mixed200 --label validation --hours 8 --seeds @valid --arms chain coupled --jobs 4
python -B -m training.deployment physical200 --profile mixed200 --label competition --hours 4 --seeds @dev --arms packed shared --jobs 2
if (!(Test-Path runs/results/REBUILD199/tape199.dll)) {
    & $cc c++ -O3 -std=c++17 -shared simulation/tape199.cpp -o runs/results/REBUILD199/tape199.dll
}
python -B -m simulation.whole_bounds200
python -B -m simulation.contention200 --label paired --seeds @dev
python -B -m simulation.audit200 --label development --seeds @dev --arms balance plus chain coupled
```

逐组原始记录为 runs/results/REBUILD200/目录/系统号_方法.json 与 .npz。progress 是在途进度，failure 是异常说明，两者均不能当作结清结果。SHA 和 DLL 摘要由每个运行单元自行记录，按相同的版本、外部摘要、请求数、上传量及物理时域配对。汇总对不同系统按真实请求数加权，置信区间按系统为簇重采。以下 Python 可在各面板全部结清后从主目录执行。

```python
from simulation.audit200 import ROOT, audit
from simulation.account200 import account
from simulation.retention200 import retention
from simulation import world200, mixed200, corpus200
import json

for label, first, generator in [('development',1994101,world200),
                                ('day',2004101,world200),
                                ('paired',1994101,mixed200),
                                ('corpus',1994101,corpus200),
                                ('competition',1994101,mixed200),
                                ('validation',2005101,mixed200)]:
    arms='balance plus chain coupled'.split()
    if label in ('validation','corpus'):
        arms='chain coupled'.split()
    if label=='competition':
        arms='packed shared'.split()
    if label=='day':
        arms='balance plus chain prefix split coupled adaptive'.split()
    inputs=label,list(range(first, first+8)),arms
    outcome=audit(*inputs)
    print(label, outcome['evidence_valid'],outcome['issues'])
    if outcome['evidence_valid']:
        for key,value in [('audit',outcome),('accounts',account(*inputs,factory=generator.make)),
                          ('retention',retention(*inputs,factory=generator.make))]:
            (ROOT/f'{label}_{key}.json').write_text(json.dumps(value,indent=1,allow_nan=False),encoding='utf8')
```

逐业务账本的 within_ms 除以各业务请求数，contribution_ms 除以全部请求数。后者才可相加。计算与有线额外时长是实付时间减按开始时速率计算的独占时间，包含过程中的容量改变。静态矩阵的访问保留下界不适用于跨多个部署的混合计数。
