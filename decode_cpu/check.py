"""Run as python -m decode_cpu.check from the repository root."""

import concurrent.futures as futures
import json
import os
import statistics
import time

import torch
from torch.nn.functional import silu

from . import routed


@torch.inference_mode()
def check():
    torch.manual_seed(517)
    torch.set_num_threads(8)
    bank = torch.empty((64, 3 * 1408 * 2048), dtype=torch.bfloat16)
    bank.normal_(std=0.02)
    tests = []
    for n, threads in [(1, 1), (1, 16), (2, 6), (12, 16)]:
        x = torch.randn(n, 2048)
        ids = torch.rand(n, 64).topk(6).indices
        weights = torch.rand(n, 6)
        y = routed(x, ids, weights, bank, threads)
        ref = torch.zeros_like(x)
        for t in range(n):
            for k in range(6):
                g, u, d = bank[ids[t, k]].float().chunk(3)
                gate = g.view(1408, 2048) @ x[t]
                up = u.view(1408, 2048) @ x[t]
                ref[t] += (d.view(2048, 1408) @ (silu(gate) * up)) * weights[t, k]
        torch.testing.assert_close(y, ref, rtol=1e-4, atol=1e-5)
        tests.append(dict(n=n, threads=threads, max_abs=(y-ref).abs().max().item(),
                          rel_l2=((y-ref).norm()/ref.norm()).item()))
    ids[0, 0] = 64
    try:
        routed(x, ids, weights, bank, 16)
    except IndexError:
        pass
    else:
        raise AssertionError("Out-of-range expert id not rejected")

    x, weights = x[:1], weights[:1]
    routes = torch.rand(48, 64).topk(6).indices.split(1)
    durations = []
    for ids in routes:
        start = time.perf_counter_ns()
        routed(x, ids, weights, bank, 16)
        durations.append((time.perf_counter_ns()-start)/1e6)
    samples = durations[8:]
    med = statistics.median(samples)
    return dict(torch=torch.__version__, affinity=sorted(os.sched_getaffinity(0)),
                seed=517, tests=tests, tokens=1, threads=16, warmup=8,
                latency_ms=samples, median_ms=med, effective_weight_GBps=6*3*1408*2048*2/med/1e6)


if __name__ == "__main__":
    with futures.ThreadPoolExecutor(max_workers=1) as pool:
        print(json.dumps(pool.submit(check).result(), indent=2))
