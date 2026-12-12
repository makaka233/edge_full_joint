# 从项目根目录复算

环境 C 源基点为 `0af7d408d1e25fa955fdc09297ddcfca27a9a572`。参数研究以 `c72ab93ddad0b23e110cc4bc3547fce19df24183` 执行，图表与审计表读取代码以 `4acf825bc2d89ea2433379d26ac9ef547d0b6f07` 执行。沿用单一入口，输出路径必须是本轮结果下新的一级子目录。Windows 上实跑使用 Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、Matplotlib，图使用微软雅黑。不依赖已编译的仿真 DLL 或模型。

## 只使用仓库内的文件

```powershell
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/portable_new --portable
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/chart_new --review runs/results/NATIVE7200_PARAM_20261212/run1
```

第一条从已发布的环境 C 请求种子重新生成按秒到达、固定和移动来源、AP 与服务身份，核对每个周期和尾窗的 SHA256。只生成输入，不执行物理。另算定长载荷、路径、动作与设备倍率。第二条用仓库中已发布的完整审计表重新生成视图，验证该次输入小文件的摘要，无须 NPY。请比较数字。不同版本的压缩器、浮点库和字体可能造成输出字节差异，若到达指纹不一致须先核查版本与输入。

## 本机完整复算

```powershell
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/full_new
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/chart_full_new --review runs/results/NATIVE7200_PARAM_20261212/full_new
```

完整复算增加五个合成 CPU 算子的原始计时及历史派发检查。旧输入固定为 `runs/results/NATIVE7200_ENV_C_20261212/study/day{23,33}/{20261113,20261117}/` 下的 requests.npy 及 whole5、split5 两组的 _hosts.npy、_terminal.npy。本机可用，20 份大文件留在原位，每组对应摘要见 [history_summary.json](../../runs/results/NATIVE7200_PARAM_20261212/run1/history_summary.json)，完整历史索引见[旧物理回执](../../runs/results/NATIVE7200_ENV_C_20261212/study/receipt.json)。缺失时完整命令会停止，不会补造数据。原始计时会随机器负载变化，核对输入、计时数量、配对次序、输出误差和线程恢复。旧物理仿真的重建另见[环境 C 说明](../NATIVE7200_ENV_C_20261212/REPRODUCE.md)。

## 本次实际命令

下列为记录，现有目录不得覆盖。重新运行时先改用新名字，测试临时目录同样要更换。

```powershell
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py --basetemp=runs/results/NATIVE7200_PARAM_20261212/tests1 > runs/results/NATIVE7200_PARAM_20261212/tests1.log 2>&1
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py --basetemp=runs/results/NATIVE7200_PARAM_20261212/tests2 > runs/results/NATIVE7200_PARAM_20261212/tests2.log 2>&1
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/run1 > runs/results/NATIVE7200_PARAM_20261212/run1.log 2>&1
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/recheck --portable > runs/results/NATIVE7200_PARAM_20261212/recheck.log 2>&1
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py --basetemp=runs/results/NATIVE7200_PARAM_20261212/tests3 > runs/results/NATIVE7200_PARAM_20261212/tests3.log 2>&1
python -B -m scripts.native_7200s audit-parameters --output runs/results/NATIVE7200_PARAM_20261212/readout --review runs/results/NATIVE7200_PARAM_20261212/run1 > runs/results/NATIVE7200_PARAM_20261212/readout.log 2>&1
```

第一次 95 通过、1 个断言失败，按独立全路径枚举与动态规划定位为四份布局多算了一个正例。修正仅涉及测试预期，随后 96 通过。加入离线图表读取测试后 97 通过。根目录之外的旧草案与历史运行未纳入本次提交。

## 校验本次发布证据

在仓库根目录通过 Python 执行。预期主运行 16 份摘要、两条执行路径共享小文件 7 份逐字节相等，并核对账本与视图身份。

```python
from pathlib import Path
import hashlib, json
root=Path("runs/results/NATIVE7200_PARAM_20261212")
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
a,b=[read(root/f/"receipt.json") for f in ("run1","recheck")]
for key,record in [("run1",a),("recheck",b)]:
    for name,digest in record["sha256"].items():
        assert sha(root/key/name)==digest
shared={k:v for k,v in b["sha256"].items() if k!="identity.json"}
assert len(a["sha256"])==16 and len(shared)==7
assert all(a["sha256"][k]==v for k,v in shared.items())
assert all(a[k]==b[k] for k in ("idle","scalar_model","actions","format_matches","requests"))
v=root/"readout"
doc=read(v/"readout.json")
assert doc["input_receipt"]==sha(root/"run1/receipt.json")
assert doc["source_commit"]==a["commit"]
assert doc["register"]==sha(v/"stage_register.csv")
assert doc["figure"]==sha(v/"resource_fit.png")
print("PASS")
```
