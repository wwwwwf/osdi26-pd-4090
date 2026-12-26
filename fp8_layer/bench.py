"""One DeepSeek-R1-shaped routed sublayer. Uses synthetic data and no checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import torch
import torch.nn.functional as F
import triton

from block import matmul, quantize


D, H, E, TOP = 7168, 2048, 256, 8
FP8 = torch.float8_e4m3fn
ELEMS = 3 * D * H
WEIGHT_BYTES = E * (ELEMS + 4 * (ELEMS // 16384))



def guard():
    uid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if len(uid) != 40 or not uid.startswith("GPU-"):
        raise RuntimeError("Use run.sh to select physical GPU 1 by UUID")
    info = subprocess.check_output([
        "nvidia-smi", "-i", "1", "--format=csv,noheader,nounits",
        "--query-gpu=index,uuid,memory.free,utilization.gpu,driver_version,name"
    ], text=True).strip().split(", ")
    if info[0] != "1" or info[1] != uid or int(info[2]) < 22000 or int(info[3]) > 5:
        raise RuntimeError("Physical GPU 1 unavailable or busy")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uid[4:]:
        raise RuntimeError("CUDA selected an unexpected GPU")
    return dict(physical_index=1, free_mib=int(info[2]), driver=info[4],
                gpu=info[5], torch=torch.__version__, cuda=torch.version.cuda,
                triton=triton.__version__, cores=sorted(os.sched_getaffinity(0)))


def weights():
    """Create unique weights on GPU and keep their only persistent copy in host DRAM."""
    w = torch.empty((E, ELEMS), dtype=FP8, pin_memory=True)
    s = torch.empty((E, ELEMS//16384), dtype=torch.float32, pin_memory=True)
    for i in range(E):
        # Build gate+up, down with blockwise symmetric dynamic E4M3FN quantization.
        for n, k, off in ((2*H, D, 0), (D, H, 2*H*D)):
            v = torch.randn((n//128, 128, k//128, 128), device="cuda") / math.sqrt(k)
            scale = v.abs().amax((1, 3)).clamp_min_(1.e-10) / 448.
            q = (v / scale[:, None, :, None]).clamp_(-448, 448).to(FP8)
            w[i, off:off+n*k].copy_(q.flatten(), non_blocking=True)
            s[i, off//16384:(off+n*k)//16384].copy_(scale.flatten(), non_blocking=True)
        if i % 8 == 7:
            torch.cuda.synchronize()
    return w, s


def dispatch(x, router):
    # Eight groups, score by top-2 sum, retain four groups, then select eight experts.
    scores = torch.sigmoid((x @ router.T).float())
    groups = scores.view(x.size(0), 8, E//8)
    keep = groups.topk(2, -1).values.sum(-1).topk(4, -1).indices
    mask = torch.zeros_like(groups[:, :, 0], dtype=torch.bool).scatter_(1, keep, True)
    prob, ids = groups.masked_fill(~mask[:, :, None], -1).flatten(1).topk(TOP, -1)
    prob = prob * (2.5 / prob.sum(-1, keepdim=True))
    perm = ids.flatten().argsort(stable=True)
    counts = torch.zeros(E, device=x.device, dtype=torch.long)
    counts.scatter_add_(0, ids.flatten(), torch.ones_like(perm))
    return perm // TOP, prob.flatten()[perm, None], counts.tolist()


def views(w, s):
    cut = 2 * H * D
    return (w[:cut].view(2*H, D), s[:cut//16384].view(2*H//128, D//128),
            w[cut:].view(D, H), s[cut//16384:].view(D//128, H//128))


def ffn(x, w, s):
    gu, gs, down, ds = views(w, s)
    gate, up = matmul(*quantize(x), gu, gs).chunk(2, -1)
    return matmul(*quantize(F.silu(gate) * up), down, ds)


def check_block(w, s):
    """Independent FP32 reference using the same encoded inputs and weights."""
    gu, gs, down, ds = views(w[0].cuda(), s[0].cuda())
    checks = []
    for weight, scales in ((gu, gs), (down, ds)):
        n, k = weight.shape
        x = torch.randn((131, k), device="cuda", dtype=torch.bfloat16)
        a, sa = quantize(x)
        got, opcode = matmul(a, sa, weight, scales, ptx=True)
        decoded_w = (weight.float().view(n//128, 128, k//128, 128) *
                     scales[:, None, :, None]).reshape(n, k)
        decoded_a = (a.float().view(-1, k//128, 128) * sa[:, :, None]).flatten(1)
        ref = decoded_a @ decoded_w.T
        err = float((got.float() - ref).norm() / ref.norm())
        if not err < .004:
            raise AssertionError(f"FP8 block matmul failed: {err}")
        checks.append(dict(m=131, n=n, k=k, ptx=opcode, rel_l2=err))
    return checks


class Signal:
    """Pair a host record notification with a device-side stream dependency."""
    def __init__(self):
        self.host = threading.Event()
        self.dev = torch.cuda.Event()

    def record(self, stream):
        self.dev.record(stream)
        self.host.set()

    def wait(self, stream):
        if not self.host.wait(30):
            raise TimeoutError("worker failed to record CUDA event")
        stream.wait_event(self.dev)


class Pipeline:
    def __init__(self, host, slots, workers):
        self.host = host
        self.slots = slots
        self.workers = workers
        self.ring = tuple(torch.empty_like(h[:slots], device="cuda") for h in host)
        self.load = torch.cuda.Stream()
        self.unload = torch.cuda.Stream()
        self.model = torch.cuda.current_stream()

    def copy(self, i):
        for buf, host in zip(self.ring, self.host):
            buf[i % self.slots].copy_(host[i], non_blocking=True)

    def loader(self, on, free):
        with torch.cuda.stream(self.load):
            for i in range(E):
                if i >= self.slots:
                    free[i - self.slots].wait(self.load)
                self.copy(i)
                on[i].record(self.load)

    def unloader(self, off, free):
        with torch.cuda.stream(self.unload):
            for i in range(E):
                off[i].wait(self.unload)
                free[i].record(self.unload)

    def run(self, x, router):
        # The one-slot control uses the model stream for both H2D and math.
        pipelined = self.slots > 1
        if pipelined:
            on, off, free = [[Signal() for _ in range(E)] for _ in range(3)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        if pipelined:
            loader = self.workers.submit(self.loader, on, free)
            unloader = self.workers.submit(self.unloader, off, free)
        out = torch.zeros_like(x, dtype=torch.float32)
        rows, probs, counts = dispatch(x, router)
        assert sum(counts) == TOP * x.size(0)
        p = 0
        for i, m in enumerate(counts):
            if pipelined:
                on[i].wait(self.model)
            else:
                self.copy(i)
            if m:
                idx = rows[p:p+m]
                w, s = (buf[i % self.slots] for buf in self.ring)
                y = ffn(x.index_select(0, idx), w, s)
                # Each token visits a given expert at most once.
                out.index_add_(0, idx, y.float() * probs[p:p+m])
            if pipelined:
                off[i].record(self.model)
            p += m
        if pipelined:
            loader.result()
            unloader.result()
        torch.cuda.synchronize()
        return out, counts, (time.perf_counter() - start) * 1.e3


def benchmark(args):
    hw = guard()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Initializing synthetic pinned expert bank", hw, flush=True)
    host = weights()
    results = dict(time=datetime.now().astimezone().isoformat(), hardware=hw, seed=args.seed,
                   synthetic=True, dim=D, intermediate=H, experts=E, top_k=TOP,
                   weight_and_scale_bytes=WEIGHT_BYTES, warmups=1, repeats=args.repeats,
                   check=check_block(*host), runs=[])
    print("FP8 kernels", results["check"], flush=True)
    router = torch.randn((E, D), device="cuda", dtype=torch.bfloat16) / math.sqrt(D)
    with ThreadPoolExecutor(max_workers=2) as workers:
        for n in args.lengths:
            x = torch.randn((n, D), device="cuda", dtype=torch.bfloat16)
            ref = None
            for slots in (1, 2, E):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                pipeline = Pipeline(host, slots, workers)
                times = []
                for step in range(args.repeats+1):
                    out, counts, ms = pipeline.run(x, router)
                    if ref is None:
                        if not bool(torch.isfinite(out).all()) or not bool(out.abs().max() > 0):
                            raise AssertionError("Invalid serialized layer result")
                        ref = out
                    elif not torch.equal(out, ref):
                        raise AssertionError(f"Ring {slots} output differs from serialized result")
                    del out
                    if step > 0:
                        times.append(ms)
                med = statistics.median(times)
                if slots == 1:
                    serial = med
                entry = dict(tokens=n, slots=slots, latency_ms=times, median_ms=med,
                             speedup=serial/med, max_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                             ring_mib=WEIGHT_BYTES * slots / E / 2**20,
                             min_rows=min(counts), max_rows=max(counts), exact_match=True)
                results["runs"].append(entry)
                print(entry, flush=True)
                args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
                del pipeline
            del x, ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 32768, 65536])
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    opts = parser.parse_args()
    if not all(n > 0 for n in opts.lengths) or opts.repeats <= 0:
        parser.error("lengths and repeats must be positive")
    benchmark(opts)
