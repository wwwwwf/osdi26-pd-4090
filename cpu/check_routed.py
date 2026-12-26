"""Run from the repo root with CUDA_VISIBLE_DEVICES='' python -m cpu.check_routed."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import concurrent.futures
import json
import statistics
import time

import torch
from torch.nn.functional import silu
from . import routed, ROW_BYTES

H, D = 1408, 2048
M = H * D


def reference(x, ids, router, bank):
    y = torch.zeros_like(x)
    for i in ids.unique().tolist():
        w = bank[i, :3*M].view(torch.float8_e4m3fn).chunk(3)
        s = bank[i, 3*M:].view(torch.float32).chunk(3)
        mats = []
        for wt, sc, (m, k) in zip(w, s, [(H, D), (H, D), (D, H)]):
            block = wt.float().view(m//128, 128, k//128, 128)
            mats.append((block * sc.view(m//128, 1, k//128, 1)).view(m, k))
        gate, up, down = mats
        for t, j in torch.nonzero(ids == i).tolist():
            v = x[t].bfloat16().float()
            z = (silu(gate @ v) * (up @ v)).bfloat16().float()
            y[t] += (down @ z) * router[t, j]
    return y


@torch.inference_mode()
def check(model):
    torch.manual_seed(517)
    torch.set_num_threads(8)
    bank = torch.empty((64, ROW_BYTES), dtype=torch.uint8)
    for row in bank:
        row[:3*M].random_(0, 256)
        row[:3*M].masked_fill_((row[:3*M] & 127) == 127, 0)
        row[3*M:].view(torch.float32).uniform_(0.0001, 0.0003)
    x = torch.randn(20, D)
    ids = torch.randn(20, 64).topk(6).indices
    ids[0, 0] = 63
    ids[0, 1] = 0
    router = torch.randn(20, 6).softmax(1)
    ref = reference(x, ids, router, bank)
    results = []
    for n, threads in [(1, 1), (1, 16), (2, 6), (20, 16), (3, 7), (1, 16)]:
        y = routed(x[:n], ids[:n], router[:n], bank, threads)
        diff = (y - ref[:n]).abs()
        rel = float(diff.norm() / ref[:n].norm())
        assert rel < 0.0015, rel
        assert torch.equal(y, routed(x[:n], ids[:n], router[:n], bank, 1))
        results.append(dict(n=n, threads=threads, max_abs=float(diff.max()),
                            rel_l2=rel, bitwise_equal_to_one_thread=True))
    invalid = ids[:1].clone()
    for value in (-1, 64):
        invalid[0, 0] = value
        try:
            routed(x[:1], invalid, router[:1], bank, 16)
        except IndexError:
            continue
        raise AssertionError("bad expert ID")

    times = []
    for selected in torch.randn(48, 64).topk(6).indices.split(1):
        t0 = time.perf_counter_ns()
        routed(x[:1], selected, router[:1], bank, 16)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    samples = times[8:]
    med = statistics.median(samples)
    report = dict(torch=str(torch.__version__), affinity=sorted(os.sched_getaffinity(0)),
                  seed=517, tests=results, invalid_ids_rejected=True, tokens=1, threads=16,
                  warmup=8, latency_ms=samples, median_ms=med,
                  effective_weight_GBps=6*3*M/med/1e6)
    if model:
        from .bench import load_real, torch_experts, compare, SEED
        torch.manual_seed(SEED)
        real_x, selected, probs, _, quant = load_real(model)
        for j, expert in enumerate(selected.tolist()):
            for p, (w, s) in enumerate(quant):
                bank[expert, p*M:(p+1)*M].copy_(w[j].flatten().view(torch.uint8))
                bank[expert, 3*M:].view(torch.float32).view(3, -1)[p].copy_(s[j].flatten())
        y = routed(real_x.float()[None], selected[None], probs[None], bank, 16)
        ref = torch_experts(quant, real_x, probs)
        report["real_weights"] = dict(ids=selected.tolist(), layer=1, seed=SEED,
                                       vs_torch_dequantized=compare(y[0], ref, 0.0015))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="optional local DeepSeek-V2-Lite directory")
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        print(json.dumps(pool.submit(check, args.model).result(), indent=2))
