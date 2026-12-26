"""Within-run, within-repeat TTFT comparisons from the raw prefill logs.

Speedup = baseline TTFT / candidate TTFT. Pair by repeat index within each
log and length. Values above 1 mean faster. The pair range describes the
observations only and does not represent a confidence interval.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"
COMPARISONS = (
    ("serial", "slp", "serial_to_slp"),
    ("slp", "dslp", "slp_to_dslp"),
    ("serial", "dslp", "serial_to_dslp"),
    ("standard", "dslp", "standard_ep_to_smallep"),
)


def payload(row):
    # Sum both ranks' logical MoE sends, excluding latent KV and weight copies.
    return sum(p["dispatch"] + p["combine"] for p in row["payload_bytes"])


def analyze(path):
    with path.open(encoding="utf-8") as source:
        config = json.loads(next(source))
        if config["kind"] != "config":
            raise ValueError(f"Missing run metadata in {path}")
        args = config["args"]
        data = {}
        for line in source:
            row = json.loads(line)
            if row["kind"] != "prefill" or row["repeat"] < 0:
                continue
            key = row["n"], row["mode"], row["repeat"]
            if key in data or not (math.isfinite(row["ttft_s"]) and row["ttft_s"] > 0):
                raise ValueError(f"Duplicate or invalid observation in {path}: {key}")
            data[key] = row
    repeats = range(args["repeats"])
    expected = {(n, m, r) for n in args["lengths"] for m in args["modes"] for r in repeats}
    if not expected or set(data) != expected:
        raise ValueError(f"Unexpected or incomplete prefill data in {path}")
    for n in sorted(args["lengths"]):
        for base, cand, label in COMPARISONS:
            if not {base, cand}.issubset(args["modes"]):
                continue
            x = [data[n, base, r] for r in repeats]
            y = [data[n, cand, r] for r in repeats]
            tx = median(row["ttft_s"] for row in x)
            ty = median(row["ttft_s"] for row in y)
            ratios = [a["ttft_s"] / b["ttft_s"] for a, b in zip(x, y)]
            ep = base == "standard"
            px = median(map(payload, x)) if ep else None
            py = median(map(payload, y)) if ep else None
            yield dict(
                run=path.stem, model=Path(config["model"]).name,
                experts="FP8" if args["fp8"] else "BF16", n=n,
                comparison=label, baseline=base, candidate=cand, trials=len(ratios),
                baseline_median_s=tx, candidate_median_s=ty,
                speedup_ratio_of_medians=tx / ty,
                ttft_reduction_pct=100 * (1 - ty / tx),
                paired_median=median(ratios), paired_min=min(ratios), paired_max=max(ratios),
                wins=sum(v > 1 for v in ratios), ties=sum(v == 1 for v in ratios),
                matching_first_tokens=sum(a["first"] == b["first"] for a, b in zip(x, y)),
                baseline_ep_bytes=px, candidate_ep_bytes=py,
                ep_reduction_pct=100 * (1 - py / px) if ep else None,
                paired_ratios=json.dumps(ratios),
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("logs", type=Path, nargs="*", default=[
        RESULTS / f"{name}.jsonl" for name in ("trial", "fp8", "ablation","trend_confirm")])
    cli.add_argument("--out", type=Path, default=RESULTS / "trend_prefill.csv")
    args = cli.parse_args()
    rows = [row for path in args.logs for row in analyze(path)]
    if not rows:
        cli.error("No comparable configurations")
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} comparisons to {args.out}")


if __name__ == "__main__":
    main()
