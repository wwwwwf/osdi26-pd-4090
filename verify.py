"""Offline consistency tests on the shipped measurements. Python stdlib only."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def validate(name):
    rows = [json.loads(l) for l in (ROOT / "results" / (name+".jsonl")).read_text(
            encoding="utf-8").splitlines()]
    cfg = rows[0]
    assert cfg["kind"] == "config" and cfg["physical"] == [2,1]
    a = cfg["args"]
    if name != "trial":
        assert rows[-1]["kind"] == "done", f"Incomplete: {name}"
    def selected(kind):
        return [r for r in rows if r["kind"] == kind and r.get("repeat",0) >= 0]
    if a.get("check"):
        refs = read("results/oracle.json")["samples"]
        checks = selected("oracle")
        assert len(checks) == len(refs) == 4
        for c in checks:
            ref = refs[c["sample"]]
            assert c["reference"] == ref["continuation"] and c["copy_equal"]
            assert min(c["cos"]) > .99
            if not a["fp8"]:
                assert c["predicted"] == c["reference"]
        paths = selected("path")
        assert len(paths) == 3 and min(r["min_kv_cos"] for r in paths) > .97
        assert all(r["exact_logits"] for r in paths if r["mode"] == "slp")
    timings = selected("prefill")
    assert len(timings) == len(a["lengths"])*len(a["modes"])*a["repeats"]
    expected = {(n,m,r) for n in a["lengths"] for m in a["modes"] for r in range(a["repeats"])}
    assert {(v["n"], v["mode"], v["repeat"]) for v in timings} == expected
    for r in timings:
        assert r["ttft_s"] > 0 and math.isclose(r["ttft_s"] * r["tok_s"],r["n"])
        if r["mode"] == "dslp":
            for counter in r["payload_bytes"]:
                assert counter["latent_kv"] == (r["n"]//2)*27*576*2
                assert counter["dispatch"] == (r["n"]//2)*26*2048*2
                assert counter["combine"] == (r["n"]//2)*26*2048*4
    for r in selected("agreement"):
        assert r["vs_slp"]["dslp"] > .97
    if "standard" in a["modes"]:
        assert len(selected("ep_check")) == len(a["lengths"])*a["repeats"]
        assert all(v["cosine"] > .97 for v in selected("ep_check"))
    mixed = selected("concurrent")
    if a.get("mixed"):
        kinds = {"1P":(1,0),"1D":(0,1),"2D":(0,2),"1P+1D":(1,1),"1P+2D":(1,2)}
        assert len(mixed) == len(kinds)*a["repeats"]
        assert {(v["workload"],v["repeat"]) for v in mixed} == {
            (k,r) for k in kinds for r in range(a["repeats"])}
        outputs = {}
        for v in mixed:
            reqs = v["requests"]
            assert tuple(sum(q["kind"]==k for q in reqs) for k in "PD")==kinds[v["workload"]]
            assert 0 < v["common_s"] <= v["wall_s"]
            for q in reqs:
                assert 0 <= q["start"] <= q["first"] <= q["end"] <= v["wall_s"]
                if q["kind"]=="P":
                    assert q["n"] == a["prefill"] and len(q["output"])==1
                else:
                    assert q["n"] == 10 and len(q["output"]) == a["decode"]
                    assert len(q["intervals_ms"]) == a["decode"]-1
                    assert math.isclose(sum(q["intervals_ms"])/(a["decode"]-1),q["tpot_ms"])
                key = (q["kind"],q["index"])
                outputs.setdefault(key,set()).add(tuple(q["output"]))
        print(name, "unique generated sequences per input", {str(k):len(v) for k,v in outputs.items()})
    if a.get("transfer"):
        assert len(selected("transfer")) == 2
        for v in selected("transfer"):
            assert v["cache_bytes"] == 27*576*2*v["n"]
            assert v["top1"][0] == v["top1"][1] and v["cosine"]>.999
    if a.get("demo"):
        assert len(selected("demo")) == 3
        assert [r["mode"] for r in selected("replay")] == ["dslp","hybrid","slp"]
    print(name, "OK,", len(timings), "prefills,", len(mixed), "workloads")


if __name__ == "__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Please run without -O")
    for run in sys.argv[1:] or ["trial","fp8","ablation","long"]:
        validate(run)
    unit = read("fp8_layer/results.json")
    assert unit["hardware"]["physical_index"] == 1 and unit["synthetic"]
    assert len(unit["runs"]) == 12
    for test in unit["runs"]:
        assert test["exact_match"] and len(test["latency_ms"]) == 5
    print("R1-shaped synthetic GPU layer OK")
