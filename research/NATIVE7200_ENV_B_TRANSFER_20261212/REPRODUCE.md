# 阶段间传输配对复现

Windows 项目根目录运行。已发布的小文件足以核对汇总与绘图，完整物理重放需本机只读 S 及项目便携 Zig。所有输出必须用未存在的路径，禁止覆盖旧档案。

## 物理与离线复核

```powershell
python -B -m scripts.native_7200s pair-env-b --transfer --output runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/repeat
python -B -m scripts.native_7200s pair-env-b --transfer-audit runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/repeat --output runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/repeat_analysis
python -B -m pytest -p no:cacheprovider -q tests/native7200/test_environment_b.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_configuration.py tests/native7200/test_config_audit.py tests/native7200/test_migration_boundaries.py --basetemp=runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/tmp_repro
```

实际运行分别使用 paired 与 analysis。第一次目录初始化失败的记录位于 physical、physical.stdout.log 和 physical.stderr.log，消耗零 GS。完成的两次命令对应 paired 和 audit 的 stdout 与 stderr。C++ 引擎将常规进度写入 stderr，须结合退出码和 receipt.json 判断成功。每套硬件单独编译，探针内置 4 路并发。每个完整物理重放会新执行 576 GS。历史硬件表、需求生成与上一轮首日参考由程序校验。按硬件、日号和需求分别存放日志和 SHA256，批次目录不跨日复用物理状态。

## 仅用 Git 中小文件复核与绘图

下方脚本核对本轮归档。重新绘图请在执行前给代码中两张图换用未占用的文件名，脚本以独占方式创建。Windows 字体使用微软雅黑。命令为

```powershell
python -B -c "from pathlib import Path; exec(Path('research/NATIVE7200_ENV_B_TRANSFER_20261212/REPRODUCE.md').read_text(encoding='utf8').split(chr(96)*3+'py' + 'thon')[1].split(chr(96)*3)[0])"
```

```python
import csv, json, hashlib, os
from pathlib import Path
import numpy as np

root=Path("runs/results/NATIVE7200_ENV_B_TRANSFER_20261212")
results=root/"analysis"
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def csvrows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def verify(path,expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,path
for name,expected in read(results/"audit.json")["hashes"].items():
    verify(results/name,expected)
days=csvrows(results/"days.csv")
periods=csvrows(results/"windows.csv")
services=csvrows(results/"services.csv")
def index(rows,extra):
    out={tuple([int(r[k]) for k in ("hardware","day","demand")]+[r["arm"]]+[int(r[k]) for k in extra]):
         {k:float(v) for k,v in r.items() if k!="arm"} for r in rows}
    assert len(out)==len(rows)
    return out
D=index(days,[])
W=index(periods,["gs"])
S=index(services,["service"])
arms=["base","office","chain","clock"]
pairs=[k[:3] for k in D if k[3]=="base"]
assert len(pairs)==12 and (len(D),len(W),len(S))==(48,576,480)
def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)
run=root/"paired"
for file,h in read(run/"receipt.json")["hashes"].items():
    verify(run/file,h)
    for name,x in read(run/file).items():
        if name.endswith(".npy"):
            continue
        verify((run/file).parent/name,x)
for key,d in D.items():
    series=[W[key+(j,)] for j in range(1,13)]
    groups=[S[key+(j,)] for j in range(10)]
    for rows in [series,groups]:
        assert d["n"]==sum(r["n"] for r in rows)
        for field in ("wireless","access","inter","cpu","penalty","e2e","absolute","rest_absolute"):
            check(sum(r["n"]*r[field] for r in rows)/d["n"],d[field])
    check(sum(r["reward"] for r in series),d["reward"])
    for row in series:
        check(row["reward"],-.01*row["e2e"]-row["holding"]-row["switch"])
    for row in series+groups+[d]:
        check(row["e2e"],sum(row[k] for k in ("wireless","access","inter","cpu","penalty")))
        check(row["net_shrink_ms"],abs(row["other_delta_ms"])-abs(row["delta_ms"]))
print("PASS: 48 days, 576 periods, 480 service strata")

os.environ["MPLCONFIGDIR"]=str((root/"mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
    "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bbc7d1","text.color":"#19374a","axes.labelcolor":"#19374a",
    "xtick.color":"#3c5366","ytick.color":"#3c5366"})
labels=["工作日","事件日","周末"]
colors=["#294866","#c56425","#008378","#7345b9"]
names=["基础静态","办公静态","后续阶段共址","定时往返"]
def save(fig,name):
    with (root/name).open("xb") as f:
        fig.savefig(f,format="png",dpi=150)
    plt.close(fig)
def dayseries(a,f):
    return np.array([D[p+(a,)][f] for p in pairs])
ticks=np.arange(12)
fig,axes=plt.subplots(3,1,figsize=(12,8.6),sharex=True)
fig.subplots_adjust(top=.83,bottom=.146,left=.098,right=.975,hspace=.36)
fig.text(.048,.946,"阶段间传输改变了多少部署差异？",fontsize=18,weight="bold")
fig.text(.048,.903,"同请求、同调度权重，每个点是一整天的请求加权均值。相对基础静态，负值代表降时延。")
for ax,a,title in zip(axes,["office","chain","clock"],["办公静态","后续阶段共址","定时往返"]):
    y=dayseries(a,"other_delta_ms")
    z=dayseries(a,"delta_ms")
    ax.axhline(0,color="#8498a8",lw=.9)
    ax.axvline(5.5,color="#abbcc9",ls="--",lw=1)
    ax.grid(axis="y",color="#e5ebf0")
    ax.vlines(ticks,y,z,color="#d48b25",lw=3,label="阶段间传输的差值",zorder=3)
    ax.scatter(ticks,y,marker="o",s=57,facecolor="white",edgecolor=colors[0],label="其余各项之和",zorder=4)
    ax.scatter(ticks,z,marker="D",s=22,color=colors[2],label="实际 E2E 差",zorder=5)
    ax.margins(y=.18)
    ax.set_title(title,loc="left",weight="bold")
    ax.set_ylabel("差值（ms）")
axes[0].text(.29,1.08,"硬件 01",transform=axes[0].transAxes)
axes[0].text(.78,1.08,"硬件 02",transform=axes[0].transAxes)
axes[-1].set_xticks(ticks,[labels[(0,2,5).index(p[1])]+"\n"+str(p[2])[-2:] for p in pairs])
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.50,.902),ncol=3,frameon=False)
fig.text(.052,.04,"下方数字为需求键尾号。各行纵轴尺度不同。空心点保留实际派发和资源竞争，仅在账面扣除阶段间有线耗时。",color="#445c72")
save(fig,"transfer.png")

fig,axes=plt.subplots(6,4,figsize=(14,13),sharex=True,sharey="row")
fig.subplots_adjust(left=.09,right=.98,bottom=.075,top=.89,hspace=.34,wspace=.12)
fig.text(.05,.95,"连续 24 小时的原始回报与任务时延",fontsize=19,weight="bold")
for col,(h,key) in enumerate([(h,k) for h in (2026121201,2026121202) for k in (20261113,20261117)]):
    axes[0,col].set_title(f"硬件 {h%100:02d}  ·  需求 {key%100}",weight="bold")
    for i,d in enumerate((0,2,5)):
        for j,f in enumerate(["reward","e2e"]):
            ax=axes[2*i+j,col]
            ax.axvspan(5.5,9.5,color="#f2eff9")
            ax.grid(axis="y",color="#e3e9ee")
            for a,c,n,ls in zip(arms,colors,names,["-","--","-",":"]):
                y=[W[(h,d,key,a,t)][f] for t in range(1,13)]
                ax.plot(range(1,13),y,color=c,ls=ls,lw=1.6,label=n)
            if not col:
                ax.set_ylabel(labels[i]+"\n"+("E2E（ms）" if j else "Reward"))
            if i==2 and j==1:
                ax.set_xlabel("GS")
                ax.set_xticks([1,3,6,9,12])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.945),ncol=4,frameon=False)
fig.text(.06,.02,"每图单独启动并连续运行 12 期，不跨日连接。浅色区间为定时组采用办公布局的时期。部分曲线重合，未平滑或删点。")
save(fig,"raw.png")
```

## 字段口径

- 逐日、逐 GS、逐服务表依次为 days.csv、windows.csv、services.csv。日期、服务均从零编号。n 是请求数，transitions 是已派发的后续阶段数。local、cross 和 hops 以这些阶段为分母，分别是同节点比例、跨区比例和平均有线跳数。跨区按源宿所属 8 节点区域计算。
- wireless 为 AP 上行，access 为 AP 到首阶段节点有线，inter 为后续阶段有线，cpu 为所有阶段 CPU 驻留，penalty 为超时的额外惩罚，单位均为每个到达请求的毫秒数。idle 项按实际选择路径和算力求空载服务耗时，只累加完成请求，再除全部到达数。有超时时不得直接把实际减 idle 解读为竞争增量。
- 各差均取本方案减基础。delta_ms 是全请求惩罚时延差，other_delta_ms 扣除 inter_delta_ms。net_shrink_ms 为其他项均值差绝对值减完整均值差绝对值。absolute 和 rest_absolute 是先对同一请求的差取绝对值、再平均，分别保留和扣除阶段间项。abs_shrink_ms 为后者减前者。两种 shrink 指标为正表示差距缩小。reduced 和 increased 按逐请求差距改变超过 10⁻⁶ ms 计数再除以全部请求。changed_first 和 changed_chain 是首阶段目的地、任一后续目的地不同的请求比例。
- 各组的 *_ticks.npy 按请求、阶段、两个时刻存放派发和 CPU 入队秒数。*_hosts.npy 为节点编号加 1，0 表示未派发。*_terminal.npy 正值为完成时刻，负值为超时时刻取负，未结束尾窗背景请求可为 0。重建时，当前阶段 CPU 驻留截止时刻为后继阶段派发或实际终止时刻。超时截断于截止点。没有把链路工作量直接当作排队时延。

## 补充检查，需本地 NPY

观察第一批记录后追加的描述性分析，不增加物理窗口。若两边都在请求到达以前完成了所有此前请求，且下一请求在首阶段派发后才到达，则标为 quiet。只统计这种条件下的首阶段选择，不能把这个子集外推到全体。仅适用本次全完成记录。

```python
from pathlib import Path
from hashlib import sha256
import csv,json
import numpy as np

root=Path("runs/results/NATIVE7200_ENV_B_TRANSFER_20261212")
rows=[]
for path in sorted((root/"paired").glob("*/day*/*/hashes.json")):
    src=path.parent
    stamps=json.loads(path.read_text())
    def load(s):
        p=src/(s+".npy")
        with p.open("rb") as f:
            import hashlib
            assert hashlib.file_digest(f,"sha256").hexdigest()==stamps[p.name]
        return np.load(p,mmap_mode="r")
    info=json.loads((src/"input.json").read_text())
    n=info["records"][-1]["first"]
    t=load("requests")["t"]
    assert len(t)>n
    def arm(name):
        when=load(name+"_ticks")[:n]
        chosen=load(name+"_hosts")[:n]
        end=load(name+"_terminal")[:n]
        assert (end>0).all()
        quiet=np.r_[True,np.maximum.accumulate(end[:-1])<t[1:n]] & (when[:,0,0]<t[1:n+1])
        wire=(when[:,1:,1]-when[:,1:,0]).sum(1)*1000
        return chosen,quiet,wire,end
    b,q,w,e=arm("base")
    for a in ["chain","office"]:
        x,u,y,f=arm(a)
        eligible=q&u
        same=(b==x).all(1)
        diff=(x[:,0]!=b[:,0])
        delta=(f-e)*1000
        inter=y-w
        rows.append(dict(hw=src.parents[1].name,day=src.parent.name[-1],key=src.name,arm=a,n=n,
            quiet=int(eligible.sum()),quiet_changed=int((eligible&diff).sum()),
            identical_hosts=int(same.sum()),abs_inter_ms=np.abs(inter).mean(),
            abs_e2e_ms=np.abs(delta).mean(),
            same_hosts_abs_ms=np.abs(delta[same]).mean(),
            changed_hosts_abs_ms=np.abs(delta[~same]).mean()))
assert len(rows)==24
with (root/"quiet.csv").open("x",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for name in ["chain","office"]:
    for hw in ["2026121201","2026121202",None]:
        L=[r for r in rows if r["arm"]==name and (not hw or r["hw"]==hw)]
        print(name,hw,*(sum(r[f] for r in L) for f in ["quiet","quiet_changed","n","identical_hosts"]),
              *(round(np.average([r[f] for r in L],weights=[r["n"] for r in L]),4)
                 for f in ["abs_inter_ms","abs_e2e_ms"]))
```
