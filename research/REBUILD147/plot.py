"""Plot saved REBUILD147 observations offline, without loading agents or the simulator."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

from verify import check_row, read, weighted


def collect(folder):
    train, dev, streams = [], [], []
    index = (folder / "metrics.jsonl").read_text(encoding="utf8").splitlines()
    if read(folder/"status.json")["config"]["single_period_batches"] != 120:
        raise ValueError("expected the 120 + 3 × 84 protocol")
    for line in index:
        m = json.loads(line)
        seed, k, kind = m["seed"], m["batch"], m["kind"]
        data = read(folder / f"{seed}-{kind}-{k:03}.json")
        rows = data["rows"]
        if m != data["metrics"] or len(rows) != 8:
            raise ValueError("metric mismatch")
        for r in rows:
            check_row(r)
        ms = weighted(rows)
        if not math.isclose(ms, 1000*m["weighted_s"]):
            raise ValueError("mean mismatch")
        u = k if k <= 120 else 120+84*(k-120)
        if kind in ("dev", "stream"):
            record = dict(seed=seed, updates=u, delay_ms=ms, under_one=m["under_one"],
                          stopped=m["risk"], severe=m["severe"], max_pending=m["peak_pending"],
                          counted=m["finished"], total=len(rows))
            (dev if kind=="dev" else streams).append(record)
        if kind not in ("train", "stream"):
            continue
        blocks = data["blocks"] or [m]
        h = 1 if kind=="train" else 2
        if len(blocks)*h != m["horizon"] or m["risk"]:
            raise ValueError("only complete delay windows supported")
        for b, block in enumerate(blocks):
            if block["objective"] != "area" or not block["updated"]:
                raise ValueError("unexpected objective or skipped update")
            start = b*h
            def quantity(r):
                steps = r["steps"]
                prev = steps[start-1]["risk"]["area"] if start else 0
                return steps[start+h-1]["risk"]["area"]-prev
            reward = -statistics.mean(map(quantity, rows))/(880200*h)
            train.append(dict(seed=seed, update=u-len(blocks)+b+1, segment=max(0,k-120),
                              periods=h, reward=reward))
    return train, dev, streams


INK, MUTED, GRID = "#142F45", "#496279", "#DBE4EC"
COLORS = ["#006E78", "#C45624"]
SEEDS = [147101, 147102]
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                     "axes.unicode_minus":False, "text.color":INK, "axes.labelcolor":MUTED,
                     "xtick.color":MUTED, "ytick.color":MUTED, "font.size":11,
                     "axes.spines.top":False, "axes.spines.left":False,
                     "axes.spines.right":False, "axes.spines.bottom":False})


def figure(title, sub):
    fig = plt.figure(figsize=(12,7.4), facecolor="white")
    fig.text(.075,.945,title,fontsize=20,weight="bold")
    fig.text(.075,.885,sub,fontsize=11, color=MUTED)
    return fig


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_minor_locator(NullLocator())


def reward_chart(folder, train):
    fig = figure("全网训练回报  /  越接近零越好", "细线为每次更新的 8 条轨迹均值，粗线为各段内最近 12 次更新的均值。纵轴按对数间距显示负值。")
    for x, label in zip([.174,.412,.606,.796],["首期训练","两周训练  1","两周训练  2","两周训练  3"]):
        fig.text(x,.817,label,weight="bold",fontsize=11)
    for i, seed in enumerate(SEEDS):
        ax = fig.add_axes([.08,.533-i*.34,.875,.25])
        ax.set_yscale("symlog",linthresh=.1)
        ax.set_ylim(-110,-.15)
        ax.set_yticks([-100,-10,-1,-.2], ["−100","−10","−1","−0.2"])
        ax.set_xlim(0,372)
        ax.set_xticks([0,32,80,120,162,204,246,288,330,372])
        grid(ax)
        for v in (120,204,288):
            ax.axvline(v,color="#A7B5C2",ls="--",lw=1)
        for segment in range(4):
            rows = [r for r in train if r["seed"]==seed and r["segment"]==segment]
            x = [r["update"] for r in rows]
            y = [r["reward"] for r in rows]
            if not x:
                ax.axvspan(288,372,color="#eff3f6")
                ax.text(330,-4,"未完整保存",ha="center",color=MUTED)
                continue
            ax.plot(x,y,color=COLORS[i],alpha=.32,lw=1.1)
            ax.plot(x[11:],np.convolve(y,np.ones(12)/12,"valid"),color=COLORS[i],lw=2.3)
        ax.text(.405,.06,f"初始化 {seed}",transform=ax.transAxes, color=COLORS[i],weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    fig.text(.516,.103,"策略更新次数",ha="center",color=MUTED)
    fig.text(.075,.045,"回报由原始记录还原。每段更换训练场景，未加入各业务单独的辅助反馈。结清期间没有策略更新。",fontsize=10,color=MUTED)
    fig.savefig(folder/"reward.png",dpi=150)
    plt.close(fig)


def delay_chart(folder, dev, streams):
    fig = figure("短期验证与两周训练的时延差异", "单位为毫秒。左侧按更新时点等距排列，右侧按训练段排列。两组都从随机权重开始。")
    for i, seed in enumerate(SEEDS):
        fig.text(.075+.18*i,.815,f"●  初始化 {seed}",color=COLORS[i],weight="bold")
    fig.text(.075,.739,"固定 8 场景，连续 4 期  /  对数纵轴",weight="bold",fontsize=12)
    fig.text(.64,.739,"两周训练，全部计分请求结清",weight="bold",fontsize=12)
    ax = fig.add_axes([.081,.248,.49,.43])
    bar = fig.add_axes([.648,.248,.314,.43])
    ax.set_yscale("log")
    ax.set_ylim(145,65000)
    ax.set_yticks([200,500,1000,2000,10000,30000], ["200","500","1,000","2,000","10,000","30,000"])
    ax.set_xticks(range(8), ["0","8","32","80","120","204","288","372"])
    ax.set_xlim(-.28,7.38)
    bar.set_xticks([1,2,3],["第 1 段","第 2 段","第 3 段"])
    bar.set_ylim(0,1760)
    bar.set_yticks([0,500,1000,1500], ["0","500","1,000","1,500"])
    bar.set_xlim(.48,3.54)
    for a in (ax,bar):
        grid(a)
        a.axhline(1000,ls="--",color="#8999AA",lw=.9)
    for i,seed in enumerate(SEEDS):
        y=[r["delay_ms"] for r in dev if r["seed"]==seed]
        ax.plot(range(len(y)), y, marker="o" if i==0 else "D", ms=6 if i==0 else 4,
                lw=2, color=COLORS[i], ls="-" if i==0 else "--")
        for j in ([0,7] if i==0 else [0,1,3]):
            if j < len(y):
                ax.annotate(f"{y[j]:,.0f}"+("*" if (i,j)==(0,0) else ""), (j,y[j]),
                            xytext=(-16 if j==7 else (18 if j==0 and i==1 else 2),10), textcoords="offset points",
                            color=COLORS[i],fontsize=10)
        z=[r["delay_ms"] for r in streams if r["seed"]==seed]
        bars=bar.bar(np.arange(len(z))+.81+.38*i,z,.345,color=COLORS[i])
        bar.bar_label(bars,fmt="%.0f",padding=5,color=COLORS[i],fontsize=10)
    if len(streams)==5:
        bar.text(3.19,60,"缺失",ha="center",color=MUTED,fontsize=10)
    ax.set_xlabel("策略更新次数",labelpad=9)
    bar.set_xlabel("每段 4 个场景，各 2 条轨迹",labelpad=9)
    fig.text(.075,.092,"* 第一组初始有 1 条停算，均值仅包括其余 7 条。短期时延为已经发生的请求驻留时间总和除以到达数。",fontsize=10,color=MUTED)
    fig.text(.075,.045,"两周训练期间策略每两期更新，场景随段更换。图中没有冻结末轮模型的两周独立验收结果。",fontsize=10,color=MUTED)
    fig.savefig(folder/"delay.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root = parser.parse_args().folder
    train, dev, streams = collect(root)
    for file, rows in (("reward",train),("development",dev),("two_weeks",streams)):
        with (root/(file+".csv")).open("w",encoding="utf-8-sig",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    reward_chart(root,train)
    delay_chart(root,dev,streams)
