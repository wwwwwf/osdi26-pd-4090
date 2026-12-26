"""Use fully contained inter-token intervals to measure interference during P."""
import argparse
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json
from summarize import dump


def split(request, p):
    start = request["first"]
    for delta in request["intervals_ms"]:
        end = start + delta / 1000
        if not p:
            yield "isolated", delta
        elif start >= p["start"] and end <= p["end"]:
            yield "during", delta
        elif start >= p["end"]:
            yield "after", delta
        else:
            yield "boundary", delta
        start = end


def collect(path):
    groups = defaultdict(list)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    a = rows[0]["args"]
    if not a.get("mixed"):
        return []
    for v in rows:
        if v["kind"] != "concurrent" or v["repeat"] < 0:
            continue
        p = next((r for r in v["requests"] if r["kind"]=="P"), None)
        for d in (r for r in v["requests"] if r["kind"]=="D"):
            for label, dt in split(d, p):
                groups[v["workload"],label].append(dt)
    return [dict(run=path.stem, experts="FP8" if a["fp8"] else "BF16", n=a["decode"],
                 workload=w, phase=phase, intervals=len(data), mean_ms=mean(data))
            for (w, phase),data in groups.items()]


def draw(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig,axes = plt.subplots(1,2,figsize=(11,4.7))
    fig.subplots_adjust(top=.70,bottom=.22,left=.13,right=.975,wspace=.43)
    ink = "#152B44"
    fig.text(.045,.90,"Decode latency while prefill is active",fontsize=18,fontweight="bold",color=ink)
    colors = ["#939FAC","#B9572C","#007F76"]
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,
               ["Decode alone","During prefill","After prefill"])],
               loc="upper left",bbox_to_anchor=(.036,.865),ncol=3,frameon=False,labelcolor=ink)
    for ax,n in zip(axes,[48,480]):
        items = {(v["workload"],v["phase"]):v["mean_ms"] for v in rows
                 if v["experts"] == "FP8" and v["n"] == n}
        if not items:
            continue
        for y,w in [(1,"1D"),(0,"2D")]:
            for j,(phase,c) in enumerate(zip(["isolated","during","after"],colors)):
                val = items.get((w if j==0 else "1P+"+w,phase))
                if val is None:
                    continue
                ypos = y+(1-j)*.24
                ax.barh(ypos,val,height=.20,color=c)
                ax.text(val+1.6,ypos,f"{val:.1f}",va="center",color=ink,fontsize=10)
        ax.set_yticks([1,0],["1 decode","2 decodes"])
        ax.set_xlabel("Mean time per token (ms)",color=ink,labelpad=7)
        ax.set_title(f"{n} output tokens   /   " + ("3 runs" if n==48 else "1 run"),loc="left",
                     color=ink,weight="bold",fontsize=11,pad=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E3EAF1")
        ax.tick_params(length=0,colors=ink)
    xmax=max(ax.get_xlim()[1] for ax in axes)*1.13
    for ax in axes:
        ax.set_xlim(0,xmax)
    fig.text(.045,.045,"DeepSeek-V2-Lite with FP8 routed experts. Prefill length 24,576. Intervals crossing a prefill boundary are excluded.",color="#435972",fontsize=9)
    fig.savefig(out/"overlap.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs",type=Path,nargs="+")
    cli.add_argument("--folder",type=Path,default=Path("results"))
    cli.add_argument("--plot",action="store_true")
    args = cli.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    data = [r for path in args.logs for r in collect(path)]
    dump(args.folder,"overlap",data)
    if args.plot:
        draw(data,args.folder)
