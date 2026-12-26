"""Summarize raw, unsmoothed measurements. Only plots require matplotlib."""
import argparse
from pathlib import Path
import csv
from collections import defaultdict
import json
import statistics as st


def dump(folder, name, rows):
    if not rows:
        return
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(paths, folder, plot):
    folder.mkdir(exist_ok=True, parents=True)
    prefills, mixed, validation, transfers, agreements = [], [], [], [], []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        cfg = rows[0]
        if cfg["kind"] != "config" or 0 in cfg["physical"]:
            raise ValueError(f"Unexpected device or metadata in {path}")
        a = cfg["args"]
        header = dict(run=path.stem, experts="FP8" if a["fp8"] else "BF16")
        groups, mixes = defaultdict(list), defaultdict(list)
        samples = []
        for r in rows:
            if r.get("repeat", 0) == -1:
                continue
            if r["kind"] == "prefill":
                groups[r["n"],r["mode"]].append(r)
            if r["kind"] == "concurrent":
                mixes[r["workload"]].append(r)
            if r["kind"] == "oracle":
                samples.append(r)
            if r["kind"] == "transfer":
                transfers.append(dict(**header,n=r["n"], cache_MiB=r["cache_bytes"]/2**20,
                                      time_ms=r["seconds"]*1e3, equal=r["logits_equal"],
                                      top1=r["top1"], cosine=r["cosine"]))
            if r["kind"] in ("agreement","ep_check"):
                agreements.append(dict(**header,n=r["n"],repeat=r["repeat"],
                                       paths="SLP-DSLP" if "vs_slp" in r else "standard-DSLP",
                                       cosine=r.get("cosine", r.get("vs_slp",{}).get("dslp"))))
        if samples:
            pairs = [(x,y) for r in samples for x,y in zip(r["predicted"],r["reference"])]
            validation.append(dict(**header, positions=len(pairs), matched=sum(x==y for x,y in pairs),
                min_cosine=min(min(r["cos"]) for r in samples),
                cpu_first_matches=sum(r["cpu_top1"]==r["reference"][0] for r in samples),
                exact_handoff=all(r["copy_equal"] for r in samples)))
        for n in a.get("lengths", []):
            for mode in a["modes"]:
                values = groups[n,mode]
                if sorted(v["repeat"] for v in values) != list(range(a["repeats"])):
                    raise ValueError(f"Incomplete series: {path}, {n}, {mode}")
                times = [v["ttft_s"] for v in values]
                median = st.median(times)
                volumes = [sum(peer["dispatch"] + peer["combine"] for peer in v["payload_bytes"])
                           for v in values if v["payload_bytes"]]
                prefills.append(dict(**header,n=n,mode=mode,trials=len(times),ttft_s=median,
                    min_s=min(times),max_s=max(times),tokens_s=n/median,
                    max_alloc_gib=max(max(v["peak_bytes"]) for v in values)/2**30,
                    ep_payload_gib=st.median(volumes)/2**30 if volumes else None))
        if a.get("mixed"):
            for name in ["1P","1D","1P+1D","2D","1P+2D"]:
                values = mixes[name]
                if sorted(v["repeat"] for v in values) != list(range(a["repeats"])):
                    raise ValueError(f"Incomplete series: {path}, {name}")
                pre = [q["ttft_s"] for v in values for q in v["requests"] if q["kind"]=="P"]
                dec = [q["tpot_ms"] for v in values for q in v["requests"] if q["kind"]=="D"]
                mixed.append(dict(**header,workload=name,trials=len(values),n=a["prefill"],
                    output_tokens=a["decode"],mean_ttft_s=st.mean(pre) if pre else None,
                    mean_tpot_ms=st.mean(dec) if dec else None,
                    mean_wall_s=st.mean(v["wall_s"] for v in values),
                    mean_common_s=st.mean(v["common_s"] for v in values),
                    mean_decode_tokens_s=st.mean(v["dec_tok_s"] for v in values) if dec else None))
    for name,data in [("prefill",prefills),("mixed",mixed),("oracle_check",validation),
                      ("handoff",transfers),("agreement",agreements)]:
        dump(folder,name,data)
    if plot:
        chart(prefills,mixed,folder)


def chart(prefills, mixed, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "axes.axisbelow":True,"axes.labelcolor":"#31485F","text.color":"#152B44",
                         "xtick.color":"#435972","ytick.color":"#435972","xtick.major.size":0,
                         "ytick.major.size":0})
    fig, axes = plt.subplots(1,2, figsize=(12,5))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.2, top=0.72, wspace=0.22)
    fig.text(0.055,0.90,"Time to first token on DeepSeek-V2-Lite",weight="bold",size=19)
    fig.text(0.055,0.83,"RTX 4090   /   Median of three runs   /   Shading shows the full range   /   Model loading excluded",color="#435972")
    for ax,fmt in zip(axes, ("BF16","FP8")):
        ax.set_title(fmt + " routed experts",loc="left",weight="bold",pad=9)
        for mode,name,color,marker in [
            ("serial","Serial","#8797A6","s"),("slp","SLP","#007F76","o"),("dslp","DSLP","#284BB3","^")]:
            items=sorted([r for r in prefills if r["mode"]==mode and r["experts"]==fmt
                          and r["n"] >= 4096 and not r["run"].endswith("ablation")],
                         key=lambda r:r["n"])
            if not items:
                continue
            x = [i["n"]/1024 for i in items]
            ax.plot(x,[i["ttft_s"] for i in items],color=color,label=name,marker=marker,lw=2.1,ms=6)
            ax.fill_between(x,[i["min_s"] for i in items],[i["max_s"] for i in items],color=color,alpha=.15,lw=0)
        ax.set_xscale("log",base=2)
        ax.set_xticks([4,8,16,32,64],["4K","8K","16K","32K","64K"])
        ax.set_xlabel("Prompt length (tokens)",labelpad=8)
        ax.set_ylabel("Seconds",labelpad=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#E3EAF1")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.legend(frameon=False,loc="upper left")
    ymax=max(a.get_ylim()[1] for a in axes)
    for ax in axes:
        ax.set_ylim(0,ymax)
    fig.text(.055,.045,"SLP streams experts from pinned host memory. DSLP combines zigzag context parallelism and SmallEP on physical GPUs 2 and 1.",size=9,color="#435972")
    fig.savefig(folder/"ttft.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs",nargs="+",type=Path)
    p.add_argument("--folder",type=Path,default=Path("results"))
    p.add_argument("--plot",action="store_true")
    args=p.parse_args()
    summarize(args.logs,args.folder,args.plot)
