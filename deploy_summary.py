"""Offline validation and comparisons of matched deployments. Standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

METRICS = ["wall_ms", "long_first_ms", "long_end_ms", "short_first_ms",
           "short_end_ms", "short_tpot_ms", "short_max_gap_ms"]


def read(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    cfg = rows[0]
    assert cfg["kind"] == "config" and rows[-1]["kind"] == "done", path
    assert len(set(cfg["physical"])) == 2 and min(cfg["physical"]) > 0
    return cfg, rows


def write(path, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)


def unpack(cfg, rows):
    a = cfg["args"]
    mode = a["engine"]
    ref, = [x["ids"] for x in rows if x["kind"] == "reference"]
    assert list(map(len, ref)) == [a["long"], a["short"], a["short"]]
    check_rows = [x for x in rows if x["kind"] == "check"]
    expected = {"hybrid": {"replica2", "tp2"}, "resident": {"replica2"}, "nccl": {"tp2"}}[mode]
    assert sorted((x["policy"], x["request"]) for x in check_rows) == sorted(
        (p,i) for p in expected for i in range(3))
    for x in check_rows:
        truth = ref[x["request"]][:2]
        assert [s["ref"] for s in x["scores"]] == truth
    checks = [s for x in check_rows for s in x["scores"]]
    # The original FP32 dot and norms can round above unity by a few ppm.
    assert all(.97 < s["cosine"] < 1.0001 for s in checks)
    print(mode, "sanity checks", len(checks), "min cosine", min(s["cosine"] for s in checks),
          "same argmax", sum(s["ref"] == s["pred"] for s in checks))
    policies = dict(hybrid=["pd", "replicas", "tp2"], resident=["pd", "replicas"],
                    nccl=["tp2"]+(["tp2_chunk"] if a["chunk"] < a["prefill"] else []))[mode]
    seen, out = set(), []
    for x in rows:
        if x["kind"] != "case":
            continue
        pol, nd, r = x["policy"], x["nd"], x["repeat"]
        assert (pol, nd, r) not in seen
        seen.add((pol, nd, r))
        tr = x["traces"]
        assert nd+1 == len(tr) and x["long"] == a["long"]
        predict = agree = 0
        for i, t in enumerate(tr):
            ts = t["stamps"]
            assert len(ts) == len(t["ids"]) == len(ref[i])
            assert 0 < ts[0] and all(u < v for u, v in zip(ts, ts[1:]))
            assert ts[-1] <= x["wall_s"]
            moved = i == 0 and pol == "pd" and a["long"] > 1
            assert t["kv_bytes"] == (a["prefill"]*27*576*2 if moved else 0)
            assert (0 < t["transfer_s"] < ts[-1] - ts[0]) if moved else t["transfer_s"] == 0
            predict += len(ts)
            agree += sum(u == v for u, v in zip(t["ids"], ref[i]))
        observed = max(t["stamps"][-1] for t in tr)
        if mode == "nccl":
            assert x["chunk"] == (a["prefill"] if pol == "tp2" else a["chunk"])
            assert len(x["rank_wall_s"]) == 2 and min(x["rank_wall_s"]) > 0
            assert math.isclose(x["rank_wall_s"][0], observed)
            assert max(x["rank_wall_s"]) == x["wall_s"]
        else:
            assert observed == x["wall_s"]
        if r < 0:
            continue
        if pol in ("pd", "replicas"):
            assert x["a"] == (r+nd-1) % 2
        first, last = tr[0]["stamps"][0], tr[0]["stamps"][-1]
        short_done = max(t["stamps"][-1] for t in tr[1:]) <= first
        during = [sum(first < s <= last for s in t["stamps"]) for t in tr[1:]]
        gaps = [v-u for t in tr[1:] for u,v in zip(t["stamps"], t["stamps"][1:])]
        out.append(dict(engine="hybrid" if mode=="hybrid" else "resident", long=a["long"],
                        nd=nd, policy=pol, repeat=r, first_gpu=cfg["physical"][x["a"]],
                        wall_ms=x["wall_s"]*1000, long_first_ms=tr[0]["stamps"][0]*1000,
                        long_end_ms=tr[0]["stamps"][-1]*1000,
                        short_first_ms=mean(t["stamps"][0] for t in tr[1:])*1000,
                        short_end_ms=mean(t["stamps"][-1] for t in tr[1:])*1000,
                        short_tpot_ms=mean(gaps)*1000, short_max_gap_ms=max(gaps)*1000,
                        handoff_ms=tr[0]["transfer_s"]*1000, matches=agree, predictions=predict,
                        shorts_done_before_long_first=int(short_done),
                        short_tokens_during_long_decode=mean(during)))
    assert seen == {(p,n,r) for p in policies for n in (1,2) for r in range(-1, a["rounds"])}
    return ref, out


def summary(paths, output):
    if not __debug__:
        raise RuntimeError("Run without -O")
    logs, data, keys = {}, [], {}
    for p in paths:
        cfg, rows = read(p)
        args = cfg["args"]
        ref, runs = unpack(cfg, rows)
        key = (runs[0]["engine"], args["long"])
        assert key not in logs or logs[key] == ref
        logs[key] = ref
        info = [cfg[k] for k in ("physical","affinity","torch","cuda","gpu")]
        info += [args[k] for k in ("prefill","short","threads")]
        assert info == keys.setdefault("common", info)
        assert args["rounds"] == keys.setdefault(key, args["rounds"])
        data.extend(runs)

    if ("hybrid", 1) in logs and ("hybrid", 8) in logs:
        assert logs["hybrid", 1][0] == logs["hybrid", 8][0][:1]
        assert logs["hybrid", 1][1:] == logs["hybrid", 8][1:]
    aggregates, comps = [], []
    for (engine, size) in logs:
        for nd in (1, 2):
            matched = [x for x in data if x["engine"]==engine and x["long"]==size and x["nd"]==nd]
            groups = {}
            header = dict(engine=engine, long=size, nd=nd)
            for x in matched:
                groups.setdefault(x["policy"], []).append(x)
            assert {"pd", "replicas", "tp2"} <= set(groups)
            for pol, group in groups.items():
                group.sort(key=lambda x: x["repeat"])
                assert [x["repeat"] for x in group] == list(range(keys[engine, size]))
                s = dict(**header, policy=pol, rounds=len(group))
                s.update((m, median(x[m] for x in group)) for m in METRICS+["handoff_ms"])
                s["matches"] = sum(x["matches"] for x in group)
                s["predictions"] = sum(x["predictions"] for x in group)
                s["shorts_done_before_long_first"] = sum(x["shorts_done_before_long_first"] for x in group)
                s["short_tokens_during_long_decode"] = median(x["short_tokens_during_long_decode"] for x in group)
                print(engine, size, nd, pol, "medians", {m:round(s[m],2) for m in METRICS+["handoff_ms"]},
                      "agreement", s["matches"], "/", s["predictions"])
                aggregates.append(s)
            assert all(x["first_gpu"] == y["first_gpu"] for x,y in zip(groups["pd"],groups["replicas"]))
            for pol in sorted(groups.keys() - {"pd"}):
                # TP/NCCL runs in a different process block. Its comparisons
                # use medians of each block. Do not infer paired wins for it.
                paired = pol == "replicas" or engine == "hybrid"
                for m in METRICS:
                    a = [x[m] for x in groups["pd"]]
                    b = [x[m] for x in groups[pol]]
                    d = [100*(x/y - 1) for x,y in zip(a,b)]
                    change = median(d) if paired else 100*(median(a)/median(b)-1)
                    comps.append(dict(**header, baseline=pol, metric=m, rounds=len(a),
                                      method="paired" if paired else "separate_blocks",
                                      pd_change_pct=change, pd_ms=median(a), baseline_ms=median(b),
                                      pd_wins=sum(x<0 for x in d) if paired else "",
                                      min_pct=min(d) if paired else "", max_pct=max(d) if paired else ""))
                    if m == "wall_ms":
                        print("   PD vs", pol, round(change,2), "%", comps[-1]["pd_wins"])
    write(output/"deploy_rounds.csv", data)
    write(output/"deploy_medians.csv", aggregates)
    write(output/"deploy_comparisons.csv", comps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    summary(a.logs, a.out)
