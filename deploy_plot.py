"""Plot medians for the full-request benchmark. Requires Matplotlib and a Chinese font."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker


def draw(folder):
    with (folder/"deploy_medians.csv").open(encoding="utf8") as f:
        rows = {(r["engine"], int(r["nd"]), r["policy"]): r for r in csv.DictReader(f)
                if int(r["long"]) == 8}
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                                    "WenQuanYi Zen Hei", "SimHei"] if name in available), None)
    if not font:
        raise RuntimeError("Chinese font required")
    ink, muted, rule = "#142C43", "#4F687D", "#E1E9F0"
    plt.rcParams.update({"font.family":font, "text.color":ink, "axes.unicode_minus":False,
                         "axes.spines.left":False, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.spines.bottom":False, "xtick.color":muted, "ytick.color":ink,
                         "xtick.major.size":0, "ytick.major.size":0})
    styles = {"replicas":("双副本","#007765"), "pd":("P/D 分离","#3453B0"),
              "tp2":("TP=2","#946139"), "tp2_chunk":("TP=2 分块","#BA854F")}
    fig, axes = plt.subplots(1,2,figsize=(13,7.7))
    fig.subplots_adjust(left=.255, right=.97, top=.80, bottom=.135, wspace=.17)
    fig.text(.045, .923, "两张 4090 上的请求完成时间与解码停顿", fontsize=20, weight="bold")
    fig.text(.045, .871, "1 条长请求（24,576 → 8）和 1 或 2 条短请求（10 → 40）同时到达。各项取 6 轮中位数，越短越好。",
             fontsize=11, color=muted)
    config = []
    y = 0
    for engine in ["hybrid","resident"]:
        for nd in [1,2]:
            start=y
            for pol in styles:
                if (engine, nd, pol) not in rows:
                    continue
                label, color = styles[pol]
                config.append((y,label,color,rows[engine,nd,pol]))
                y+=1
            name = "FP8 混合" if engine=="hybrid" else "BF16 常驻"
            axes[0].text(-.62, (start+y-1)/2, name+"\n"+str(nd)+" 条短请求", ha="left",
                         va="center", transform=axes[0].get_yaxis_transform(), fontsize=11, weight="bold")
            if nd!=2 or engine!="resident":
                for ax in axes:
                    ax.axhline(y-.16, color=rule, lw=1, clip_on=False,
                              xmin=-.64 if ax is axes[0] else 0)
            y+=.68
    for i,(ax,field,divisor,title) in enumerate(zip(axes, ["wall_ms","short_max_gap_ms"],
            [1000,1], ["全部请求完成时间（秒）","短请求最长相邻 token 间隔（毫秒）"])):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.set_ylim(y-1.05,-.72)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.tick_params(axis="x",labelsize=9,pad=7)
        ax.grid(axis="x",color=rule,lw=.7)
        ax.set_yticks([])
        peak = max(float(r[field])/divisor for _,_,_,r in config)
        ax.set_xlim(0, 1.19*peak)
        for yy, label, color, row in config:
            if i==0:
                ax.text(-.035, yy, label, transform=ax.get_yaxis_transform(),
                        ha="right",va="center",fontsize=10,color=color)
            val=float(row[field])/divisor
            ax.barh(yy,val,height=.53,color=color)
            ax.text(val+.018*peak, yy, f"{val:.2f}" if i==0 else f"{val:.0f}",
                    va="center",fontsize=9.8,weight="bold")
    fig.text(.045,.041,"长请求在 P/D 分离时跨卡传输 KV，双副本保留本地 KV。BF16 的 TP=2 使用 NCCL，分块大小为 4,096 个 token。",
             fontsize=10,color=muted)
    fig.savefig(folder/"deploy.png",dpi=162)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("results"))
    draw(parser.parse_args().folder)
