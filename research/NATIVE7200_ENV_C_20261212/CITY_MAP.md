# 环境 C 城市网络与业务来源

![城市网络与双来源业务](../../runs/results/NATIVE7200_ENV_C_20261212/city_map.png)

图中每个带编号的框是一处可计算且有无线接入点的场址。深色框是区内两座交换站，浅色框是汇聚站，白框是邻里站。框中文字为机器类别，和线路层级分开。每条线代表一条双向物理线路，图例标出每方向的额定带宽和线路条数。交叉处不增加节点。位置仅用于说明连接关系，不表示距离或传播时间。

各区居住比例为移动居民初始住址的抽样概率。固定设备数量由六类设备逐区相加。行为识别同时由移动居民和固定设备请求。图中容量和业务来自[设施表](../../configs/native7200/city_infrastructure.json)、[活动参数](../../configs/native7200/environment_c.json)和[服务表](../../configs/native7200/city_workloads.json)，没有使用实验得分。

## 复绘

在项目根目录、安装有微软雅黑的 Windows 上运行。仅加载配置并构图。输出采用独占写入，复绘时使用新的文件名。

```python
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from edge_joint.native7200.paths import CONFIG, RESULTS
from edge_joint.native7200.validation.city_infrastructure import hardware

def load(name):
    return json.loads((CONFIG/name).read_text(encoding="utf8"))

h = hardware()
activity = load("environment_c.json")
services = load("city_workloads.json")["services"]
mob = activity["residents"]
dev = activity["devices"]
units = [sum(row) for row in dev["units_by_region"]]
districts = dict(residential="住宅区", office="办公区", commercial="商业区", mixed="混合区")
machines = dict(micro="微型", access="接入", edge="边缘", cache="缓存",
                gateway="网关", compute="计算", campus="园区", storage="存储")
jobs = dict(traffic="交通视频", visual_search="图像检索", activity="行为识别",
            acoustic="声事件", machinery="设备振动", speech="语音", point_cloud="点云",
            air_quality="空气监测", gesture="手势", ocr="文字识别")
styles = {100:("#397e8e",1.9), 200:("#c87112",2.7), 400:("#6951b2",3.6), 1000:("#174a80",4.8)}
lines = list(zip(h["edges"], h["link_Mbps_each_direction"], strict=True))
counts = Counter(b for e,b in lines)
assert list(districts) == h["regions"] == activity["regions"]
assert len(lines) == len({tuple(sorted(e)) for e,b in lines}) == 52
assert set(styles) == set(counts)
assert set(mob["services"]) | set(dev["services"]) == set(range(len(services)))

plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False})
fig = plt.figure(figsize=(16,11.7), facecolor="white")
ax = fig.add_axes((0,0,1,1), xlim=(0,1600), ylim=(1170,0))
ax.set_axis_off()
navy, muted, accent = "#152f47", "#405a70", "#006f6e"

def text(x,y,s,pts=12,c=navy,bold=False,align="left"):
    ax.text(x,y,s,fontsize=pts,color=c,ha=align,va="center",zorder=7,
            fontweight="bold" if bold else "normal")

def box(x,y,w,height,color,outline,r=12,z=1):
    ax.add_patch(FancyBboxPatch((x,y),w,height,facecolor=color,edgecolor=outline,
                 boxstyle=f"round,pad=0,rounding_size={r}",linewidth=1.0,zorder=z))

def line(a,b,color,width,z=2):
    ax.plot(*zip(a,b),color=color,lw=width,zorder=z,solid_capstyle="round")

text(44,46,"环境 C   /   城市边缘网络与双来源业务",23,bold=True)
text(1554,46,f'{len(h["roles"])} 个场址     {len(lines)} 条双向链路     每站 AP 上行 {h["ap_Mbps"]} Mbps',
     13,muted,align="right")
line((44,89),(1556,89),"#d5e0e8",1)
text(45,126,"单向带宽",13,bold=True)
for x,(rate,(color,width)) in zip([182,414,646,878],styles.items()):
    line((x,126),(x+39,126),color,width)
    text(x+51,126,f"{rate} Mbps × {counts[rate]}",12)
text(1554,126,"深色为交换站，线条交叉处不相连",12,muted,align="right")

local = [(625,470),(625,289),(450,470),(450,289),
         (284,425),(119,470),(284,334),(119,289)]
positions = {}
for i,name in enumerate(h["regions"]):
    ox = 42 if i%2 == 0 else 892
    oy = 164 if i<2 else 610
    box(ox,oy,666,355,"#f4f8fb","#d7e3ec",19)
    title_y = oy+41 if i<2 else oy+314
    subtitle_y = title_y+39 if i<2 else title_y-39
    text(ox+27,title_y,districts[name],18,bold=True)
    text(ox+638,title_y,f'住址概率 {mob["home_share"][i]:.0%}     固定设备 {units[i]} 台',
         12,accent,True,"right")
    cpu,ram,ssd = [sum(h[k][8*i:8*i+8]) for k in ("cpu_CU_s","ram_GiB","ssd_GiB")]
    text(ox+28,subtitle_y,f"CPU  {cpu:g} CU/s         RAM  {ram:g} GiB         SSD  {ssd:g} GiB",12,muted)
    for j,(x,y) in enumerate(local):
        positions[8*i+j] = (x if i%2 == 0 else 1600-x,y if i<2 else 1129-y)

assert len(positions) == len(set(positions.values())) == 32
for j,((a,b),rate) in enumerate(lines):
    color,width = styles[rate]
    if a//8 != b//8:
        line(positions[a],positions[b],"white",width+4,3+j/100)
    line(positions[a],positions[b],color,width,3.005+j/100)

for n,(x,y) in positions.items():
    layer = n%8
    face = navy if layer < 2 else "#dcebf3" if layer < 4 else "white"
    box(x-51,y-21,102,42,face,navy if layer<2 else "#99b3c5",10,5)
    text(x,y,f'{n:02d}  {machines[h["roles"][n]]}',12,
         "white" if layer<2 else navy,True,"center")

text(800,511,"城域互联",12,muted,True,"center")
line((44,997),(1556,997),"#d5e0e8",1)
line((800,1022),(800,1134),"#d5e0e8",1)
for x,src,title,detail in (
    (48,mob,f'移动居民    {mob["count"]:,} 人',"出行改变接入点，活动状态影响请求强度和服务选择"),
    (846,dev,f"固定设备    {sum(units)} 台","长期绑定场址与业务类型，按区域节律和事件提交批次")):
    text(x,1039,title,16,accent,True)
    text(x,1083,"   /   ".join(jobs[services[k]["name"]] for k in src["services"]),13,navy,True)
    text(x,1126,detail,12,muted)

target = RESULTS/"NATIVE7200_ENV_C_20261212"/"city_map.png"
target.parent.mkdir(parents=True,exist_ok=True)
with target.open("xb") as f:
    fig.savefig(f,format="png",dpi=160)
plt.close(fig)
```
