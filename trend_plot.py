"""Draw paired speedups. Requires matplotlib and a CJK font."""
import csv
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

def load(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def draw(folder):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","WenQuanYi Zen Hei","SimHei"]:
        if font in fonts:
            break
    else:
        raise RuntimeError("A CJK font is required to regenerate the figure")
    ink,muted,green,blue,gold = "#142C43","#526D81","#007B69","#2853AE","#B44C24"
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"text.color":ink,
        "ytick.color":muted,"xtick.color":muted,"xtick.major.size":0,"ytick.major.size":0,
        "axes.labelcolor":muted,"font.size":10})
    fig, axs = plt.subplots(2,2,figsize=(13,8.6))
    fig.subplots_adjust(left=.12,bottom=.12,top=.755,right=.97,hspace=.68,wspace=.40)
    fig.text(.05,.92,"哪些优化能让混合 MoE 推理更快？",size=21,weight="bold")
    fig.text(.05,.865,"DeepSeek-V2-Lite    /    RTX 4090 × 2     ·     同轮配对加速比，超过 1× 表示有收益。点为中位数，细线为实测范围。",color=muted,size=11)
    pre=load(folder/"trend_prefill.csv")
    controls=load(folder/"trend_pairs.csv")
    def setup(ax,title,subtitle):
        ax.spines[:].set_visible(False)
        ax.text(0,1.21,title,weight="bold",size=13,transform=ax.transAxes)
        ax.text(0,1.075,subtitle,size=9.2,color=muted,transform=ax.transAxes)
        ax.set_axisbelow(True)
    ax=axs[0,0]
    setup(ax,"单卡流水线与双卡扩展","FP8 路由专家，横轴为输入长度。主扫描 3 轮，独立复测 6 轮。")
    x=[4,8,16,20,32,64]
    for cmp,color,label,shift in [("serial_to_slp",green,"SLP 对串行",-.055),("slp_to_dslp",blue,"DSLP 对 SLP",.055)]:
        r=[v for v in pre if v["run"]=="fp8" and v["comparison"]==cmp]
        assert [int(v["n"])//1024 for v in r]==x
        xx=[j+shift for j in range(len(x))]
        ax.vlines(xx,[float(v["paired_min"]) for v in r],[float(v["paired_max"]) for v in r],color=color,lw=1.3)
        ax.plot(xx,[float(v["paired_median"]) for v in r],color=color,marker='o',lw=1.9,ms=6,label=label)
    check=[v for v in pre if v["run"]=="trend_confirm" and v["comparison"]=="slp_to_dslp"]
    top=1.55
    if check:
        xx=[x.index(int(v["n"])//1024)+.17 for v in check]
        top=max(top,max(float(v["paired_max"]) for v in check)+.15)
        ax.vlines(xx,[float(v["paired_min"]) for v in check],[float(v["paired_max"]) for v in check],color=gold,lw=1.4)
        ax.scatter(xx,[float(v["paired_median"]) for v in check],marker="D",s=33,color=gold,label="双卡复测",zorder=4)
    ax.set_xticks(list(range(len(x))),[str(i)+"K" for i in x])
    ax.set_ylim(min([.70]+[float(v["paired_min"])-.05 for v in check]),top)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(.2))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f×"))
    ax.grid(axis='y',color='#E7EDF2')
    ax.axhline(1,color=muted,ls='--',lw=1)
    ax.legend(loc='upper left',frameon=False,ncol=3,fontsize=8.4,columnspacing=1,handlelength=1.5)
    def dot(ax,labels,values,colors):
        ax.grid(axis="x",color="#E7EDF2")
        ax.axvline(1,color=muted,ls="--",lw=1)
        for i,((m,a,b),color) in enumerate(zip(values,colors)):
            ax.hlines(i,a,b,color=color,lw=1.6)
            ax.scatter(m,i,color=color,s=48,zorder=3)
            ax.annotate(f"{m:.2f}×",(b,i),xytext=(8,0),textcoords="offset points",
                        va="center",weight="bold",size=10,color=color)
        ax.set_ylim(len(values)-.5,-.5)
        ax.set_yticks(range(len(labels)),labels)
        ax.tick_params(axis="y",pad=7)
        lo=min(.95,min(v[1] for v in values))
        hi=max(1.08,max(v[2] for v in values))
        ax.set_xlim(lo-(hi-lo)*.06,hi+(hi-lo)*.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f×"))
    ax=axs[0,1]
    setup(ax,"双卡专家通信","BF16 路由专家，SmallEP 对传统 EP，按首 token 耗时比较。")
    rows=[v for v in pre if v["comparison"]=="standard_ep_to_smallep"]
    dot(ax,["4K","16K","32K"],[tuple(float(v[k]) for k in ["paired_median","paired_min","paired_max"]) for v in rows],[green]*3)
    def get(case,size,metric,base):
        row=next(v for v in controls if v["case"]==case and int(v["size"])==size and
                 v["metric"]==metric and v["base"]==base and v["candidate"]==("dual" if case=="decode" else "separate"))
        return tuple(float(row[k]) for k in ["speedup","low","high"])
    ax=axs[1,0]
    setup(ax,"预填充与解码分卡","固定解码卡，对照同卡混跑。P 为 24K 输入，D 为 40 个输出。")
    dot(ax,["1D  总耗时","2D  总耗时","1D  重叠期 TPOT","2D  重叠期 TPOT"],
        [get("pd",n,metric,"shared") for metric in ("wall_s","during_ms") for n in (1,2)],
        [green,green,blue,blue])
    ax=axs[1,1]
    setup(ax,"相同两条请求的解码吞吐","双流对两种基线。10 和 4K 表示初始上下文长度。")
    dot(ax,["10  对轮流执行","4K  对轮流执行","10  对合批","4K  对合批"],
        [get("decode",n,"throughput",base) for base in ("sequential","batch") for n in (10,4096)],
        [blue,blue,gold,gold])
    fig.text(.052,.035,"下排使用 FP8 路由专家，各 4 轮。TPOT 表示相邻输出 token 的平均间隔。右下图每条请求固定解码 16 步，排除预填充。",color=muted,fontsize=10)
    fig.savefig(folder/"trend.png",dpi=165)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("results"))
    draw(p.parse_args().folder)
