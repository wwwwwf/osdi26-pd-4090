"""Validate same-work controls and compute per-round speedups. Standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent / "results"


def write(folder, name, rows):
    if not rows:
        return
    with (folder / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(rows, case, size, metric, base, new, higher=False):
    left, right = [], []
    for r in sorted(rows):
        left.append(rows[r][base][metric])
        right.append(rows[r][new][metric])
    if any(x is None for x in left+right):
        return None
    ratios = [y/x if higher else x/y for x,y in zip(left,right)]
    return dict(case=case, size=size, metric=metric, base=base, candidate=new,
                rounds=len(ratios), wins=sum(x>1 for x in ratios), speedup=median(ratios),
                low=min(ratios),high=max(ratios), baseline_median=median(left),
                candidate_median=median(right), ratios=json.dumps(ratios))


def get_pd(v, args):
    p = v["p"]
    durations, during, first5, first_tokens = [], [], [], []
    n_early = 0
    assert v["wall_s"]>0 and len(v["dec"])==v["nd"]
    assert (p is None)==(v["policy"]=="alone")
    for q in v["dec"]:
        ts = q["stamps"]
        assert len(ts)==len(q["ids"])==args["output"]
        assert q["start"]<=ts[0] and ts[-1]<=v["wall_s"]
        first_tokens.append(ts[0]-q["start"])
        for i,(start,end) in enumerate(zip(ts,ts[1:])):
            dt = (end-start)*1e3
            assert dt>0
            durations.append(dt)
            inside = p and start>=p["start"] and end<=p["end"]
            if inside:
                during.append(dt)
            if i<5:
                first5.append(dt)
                n_early += int(bool(inside))
    return dict(nd=v["nd"], repeat=v["repeat"], policy=v["policy"],
                wall_s=v["wall_s"], p_ttft_s=p["end"]-p["start"] if p else None,
                d_ttft_s=mean(first_tokens), tpot_ms=mean(durations),
                during_ms=mean(during) if during else None,during_intervals=len(during),
                early_ms=mean(first5),early_intervals=len(first5),early_inside=n_early)


def analyze(path, out):
    log=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    config=log[0]
    args=config["args"]
    assert config["kind"]=="config" and len(set(config["physical"]))==2 and min(config["physical"])>0
    assert log[-1]["kind"]=="done"
    data=[v for v in log if v.get("repeat",-1)>=0]
    cmp, pd, decode = [], [], []
    rounds=range(args["rounds"])
    if "pd" in args["parts"]:
        for nd in [1,2]:
            rows={r:{} for r in rounds}
            tokens=[set() for _ in range(nd)]
            first=set()
            for v in data:
                if v["kind"]!="pd" or v["nd"]!=nd:
                    continue
                row = get_pd(v,args)
                pd.append(row)
                group=rows[v["repeat"]]
                assert v["policy"] not in group
                group[v["policy"]]=row
                for i,q in enumerate(v["dec"]):
                    tokens[i].add(tuple(q["ids"]))
                if v["p"]:
                    first.add(v["p"]["token"])
            assert len(first)==1 and all(len(ids)==1 for ids in tokens)
            print("P and D tokens matched across placements for",nd,"D")
            for base in ["shared","both","alone"]:
                names=["tpot_ms","early_ms","d_ttft_s"]
                if base!="alone":
                    names+=["wall_s","p_ttft_s","during_ms"]
                for metric in names:
                    result=compare(rows,"pd",nd,metric,base,"separate")
                    if result:
                        cmp.append(result)
    if "decode" in args["parts"]:
        refs={v["n"]:v for v in log if v["kind"]=="reference"}
        for n in (10,4096):
            rows={r:{} for r in rounds}
            for v in data:
                if v["kind"]!="decode" or v["n"]!=n:
                    continue
                steps=args["steps"]
                size=1 if v["mode"]=="single" else 2
                assert len(v["ids"])==size and v["scored"]==steps*size
                assert v["min_cos"]>.97
                matched=sum(a==b for i,seq in enumerate(v["ids"])
                            for a,b in zip(seq,refs[n]["expected"][i]))
                assert v["matched"]==matched
                assert v["mode"]=="batch" or matched==size*steps
                assert math.isclose(steps*size/v["wall_s"],v["throughput"])
                assert all(len(ts)==steps and all(a<b for a,b in zip([0]+ts,ts))
                           for ts in v["arrivals"])
                row = {k:v[k] for k in ("n","repeat","mode","wall_s","throughput",
                                         "matched","scored","min_cos")}
                row["per_request"]=v["throughput"]/size
                decode.append(row)
                group=rows[v["repeat"]]
                assert v["mode"] not in group
                group[v["mode"]]=row
            for base,new in [("single","dual"),("sequential","dual"),("batch","dual"),
                             ("single","batch"),("sequential","batch")]:
                for metric in ("throughput","per_request"):
                    cmp.append(compare(rows,"decode",n,metric,base,new,True))
    for v in cmp:
        print(f'{v["case"]} {v["size"]} {v["metric"]} {v["base"]}->{v["candidate"]} '
              f'{v["speedup"]:.3f}x [{v["low"]:.3f},{v["high"]:.3f}], wins {v["wins"]}/{v["rounds"]}')
    out.mkdir(parents=True,exist_ok=True)
    write(out,"trend_pairs.csv",cmp)
    write(out,"trend_pd.csv",pd)
    write(out,"trend_decode.csv",decode)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",nargs="?",type=Path,default=ROOT/"trend_fp8.jsonl")
    p.add_argument("--out",type=Path,default=ROOT)
    a=p.parse_args()
    analyze(a.log,a.out)
