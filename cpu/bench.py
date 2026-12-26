"""CPU-only functional tests and timing for the block-scaled E4M3FN kernels."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import platform
import random
import time

affinity = sorted(os.sched_getaffinity(0))
import numpy as np
import torch

lib = ct.CDLL(str(Path(__file__).resolve().parent / "libfp8.so"))
lib.decode_all.argtypes = [ct.c_void_p] * 2
lib.decode_all.restype = None
lib.gemv.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4
lib.moe.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 5
B = 128
FP8 = torch.float8_e4m3fn
BF = torch.bfloat16
NT = int(os.environ.get("OMP_NUM_THREADS", "16"))
SEED = 20261226
MODES = ("prescale_trunc_bf16", "postscale_32", "postscale_128")


def pointers(*arrays):
    assert all(t.is_contiguous() and t.device.type == "cpu" for t in arrays)
    return tuple(t.data_ptr() for t in arrays)


def dequant(w, scale):
    m, k = w.shape[-2:]
    blocks = w.float().view(-1, m // B, B, k // B, B)
    return (blocks * scale.reshape(-1, m // B, 1, k // B, 1)).view(w.shape)


def quantize(w):
    m, k = w.shape[-2:]
    blocks = w.float().view(-1, m // B, B, k // B, B)
    s = (blocks.abs().amax((2, 4)) / 448).clamp_min(1e-12)
    vals = blocks / s[:, :, None, :, None]
    return vals.clamp_(-448, 448).to(FP8).view(w.shape), s


def compare(y, ref, threshold=None):
    delta = (y.float() - ref.float()).abs()
    relative = (delta.norm() / ref.float().norm().clamp_min(1e-12)).item()
    if not math.isfinite(relative) or (threshold is not None and relative > threshold):
        raise RuntimeError(f"relative L2 error {relative}, allowed {threshold}")
    return dict(p95_abs=torch.quantile(delta, 0.95).item(),
                max_abs=delta.max().item(), relative_l2=relative)


def check_codes():
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = torch.empty(256, dtype=BF)
    lib.decode_all(*pointers(codes, decoded))
    reference = codes.view(FP8).to(BF)
    torch.testing.assert_close(decoded, reference, atol=0, rtol=0, equal_nan=True)
    assert torch.signbit(decoded[128]) and not torch.signbit(decoded[0])
    return {"all_codes": 256, "including_nan": 2, "negative_zero": True}


def make_gemv(data, x, out, mode):
    w, s = data
    m, k = w.shape
    assert w.dtype == FP8 and x.dtype == BF and out.dtype == s.dtype == torch.float32
    assert x.shape == (k,) and out.shape == (m,) and s.shape == (m//B, k//B)
    args = (*pointers(w, s, x, out), m, k, mode, NT)

    def call():
        if lib.gemv(*args):
            raise RuntimeError("invalid GEMV call")
    return call


def make_experts(weights, x, router, fine):
    (g, gs), (u, us), (d, ds) = weights
    e, m, k = g.shape
    assert e <= NT and x.dtype == BF and router.dtype == torch.float32
    assert x.shape == (k,) and router.shape == (e,)
    for w, s in weights:
        assert w.dtype == FP8 and s.dtype == torch.float32
        assert s.shape == (e, w.shape[1] // B, w.shape[2] // B)
    assert g.shape == u.shape and d.shape == (e, k, m)
    mid = torch.empty(e, m, dtype=BF)
    partial = torch.empty(e, k)
    y = torch.empty(k)
    buffers = (g, gs, u, us, d, ds, x, router, mid, partial, y)
    args = (*pointers(*buffers), e, m, k, int(fine), NT)

    def call(keep_alive=buffers):
        if lib.moe(*args):
            raise RuntimeError("invalid MoE call or insufficient OpenMP workers")
    return call, y


def torch_experts(weights, x, router):
    y = torch.zeros_like(x, dtype=torch.float)
    for i, p in enumerate(router):
        g, u, d = (dequant(w[i], s[i]) for w, s in weights)
        hidden = (torch.nn.functional.silu(g @ x.float()) * (u @ x.float())).to(BF)
        y += p * (d @ hidden.float())
    return y


def check_experts(weights, x, router):
    global_call, gy = make_experts(weights, x, router, False)
    fine_call, fy = make_experts(weights, x, router, True)
    global_call()
    for _ in range(4):
        fine_call()
        assert torch.equal(gy, fy), "per-expert synchronization disagreed with global barrier"
    ref = torch_experts(weights, x, router)
    return {"global_fine_bitwise_equal": True, "vs_torch_dequantized": compare(fy, ref, 0.0015)}


def load_real(path):
    from safetensors import safe_open
    path = Path(path)
    prefix = "model.layers.1.mlp."
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        key = prefix + name + ".weight"
        with safe_open(path / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).clone()

    x = torch.randn(2048).to(BF)
    probs = torch.softmax(read("gate").float() @ x.float(), 0)
    router, ids = torch.topk(probs, 6)
    orig = [torch.stack([read(f"experts.{i}.{proj}_proj") for i in ids.tolist()])
            for proj in ("gate", "up", "down")]
    weights = [quantize(w) for w in orig]
    return x, ids, router, orig, weights


def check_real(path):
    path = Path(path)
    x, ids, router, orig, weights = load_real(path)
    result = check_experts(weights, x, router)
    result.update(checkpoint=path.name, layer=1, ids=ids.tolist(),
                  description="BF16 weights requantized to E4M3FN, synthetic BF16 input")
    fn, y = make_experts(weights, x, router, True)
    fn()
    base = torch.zeros_like(y)
    for g, u, d, p in zip(*orig, router):
        hid = (torch.nn.functional.silu(g.float() @ x.float()) * (u.float() @ x.float())).to(BF)
        base += p * (d.float() @ hid.float())
    result["vs_unquantized_weights"] = compare(y, base)
    return result


def benchmark(calls, weight_bytes, repeats, warmup):
    order = list(calls)
    rng = random.Random(SEED)
    samples = {k: [] for k in calls}
    # Different thread pools may spin after a call. Keep them in separate
    # phases and allow idle workers from the previous phase to sleep.
    time.sleep(0.5)
    next_bank = 0
    for i in range(warmup + repeats):
        rng.shuffle(order)
        for name in order:
            group = calls[name]
            call = group[next_bank % len(group)]
            next_bank += 1
            start = time.perf_counter_ns()
            call()
            duration = time.perf_counter_ns() - start
            if i >= warmup:
                samples[name].append(duration)
    result = {}
    for name, ns in samples.items():
        p10, p50, p90 = np.percentile(ns, [10, 50, 90])
        result[name] = dict(p10_us=p10 / 1000, median_us=p50 / 1000, p90_us=p90 / 1000,
                            weight_bytes=weight_bytes[name], GB_s=weight_bytes[name] / p50,
                            raw_ns=ns)
    return result


def blas_calls(w, x, out):
    blas = ct.CDLL("libopenblas.so.0")
    blas.openblas_set_num_threads(ct.c_int(NT))
    blas.openblas_get_config.restype = ct.c_char_p
    gemv = blas.cblas_sgemv
    gemv.restype = None
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    gemv.argtypes = [i, i, i, i, f, p, i, p, i, f, p, i]
    assert w.is_contiguous() and w.dtype == x.dtype == out.dtype == torch.float32
    _, m, k = w.shape
    calls = []
    for mat in w:
        a, b, c = pointers(mat, x, out)
        args = (101, 111, m, k, 1., a, k, b, 1, 0., c, 1)
        calls.append(lambda args=args: gemv(*args))
    return calls, {"config": blas.openblas_get_config().decode(), "threads": blas.openblas_get_num_threads()}


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(NT)
    e, m, k = 8, 2048, 7168
    info = dict(affinity=affinity, threads=NT, seed=SEED, warmup=args.warmup,
                repeats=args.repeats, python=platform.python_version(), torch=str(torch.__version__),
                cpu=next(ln.split(":")[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                         if ln.startswith("model name")),
                backend="vdpbf16ps" if lib.has_dpbf16() else "avx512_fma",
                shape=dict(activated_experts=e, intermediate=m, hidden=k), codes=check_codes())
    if args.model:
        info["real_weights_test"] = check_real(args.model)
    print("CPU checks", info, flush=True)
    x = torch.randn(k).to(BF)
    router = torch.randn(e).softmax(0)

    def random_weights(rows, cols):
        # Uniform finite bit patterns cover both signs and subnormals.
        raw = torch.randint(0, 256, (e, rows, cols), dtype=torch.uint8)
        raw.masked_fill_((raw & 127) == 127, 0)
        scales = (torch.rand(e, rows // B, cols // B) + 0.5) * 0.0001
        return raw.view(FP8), scales

    weights = [random_weights(m, k), random_weights(m, k), random_weights(k, m)]
    w, s = weights[0]
    fp32 = dequant(w, s)
    xf = x.float()
    out = torch.empty(m)
    ref = fp32[0] @ xf
    truncated = (fp32[0].view(torch.int32) & -65536).view(torch.float32)
    exact = truncated @ xf
    bf_ref = (fp32[0].to(BF).float() @ xf).to(BF)
    calls, sizes, checks = {}, {}, {}
    for mode, name in enumerate(MODES):
        calls[name] = [make_gemv((w[i], s[i]), x, out, mode) for i in range(e)]
        sizes[name] = m * k
        calls[name][0]()
        checks[name] = {"matched_reference": compare(out, ref if mode else exact, 2e-6),
                        "vs_bf16_rounded": compare(out.to(BF), bf_ref)}
    blas, info["openblas"] = blas_calls(fp32, xf, out)
    sizes["openblas_fp32"] = m * k * 4
    blas[0]()
    checks["openblas_fp32"] = compare(out, ref, 2e-6)
    info["gemv_checks"] = checks
    info["moe_checks"] = check_experts(weights, x, router)
    if not args.test_only:
        if len(os.sched_getaffinity(0)) < NT:
            raise RuntimeError("OpenBLAS needs access to all requested worker cores")
        info["gemv"] = benchmark(calls, sizes, args.repeats, args.warmup)
        experts = {name: make_experts(weights, x, router, f)
                   for name, f in (("global_barrier", False), ("expert_barrier", True))}
        info["moe"] = benchmark({name: [call] for name, (call, _) in experts.items()},
                                {name: 3*e*m*k for name in experts}, args.repeats, args.warmup)
        info["gemv"].update(benchmark({"openblas_fp32": blas}, sizes, args.repeats, args.warmup))
        for task in Path("/proc/self/task").iterdir():
            try:
                if not os.sched_getaffinity(int(task.name)).issubset(affinity):
                    raise RuntimeError("worker escaped process CPU set")
            except ProcessLookupError:
                pass
    Path(args.output).write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    for group in ("gemv", "moe"):
        for name, values in info.get(group, {}).items():
            print(f"{name:24} {values['median_us']:9.2f} us   {values['GB_s']:7.2f} GB/s")
    print("Verified and saved", args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="optional local DeepSeek-V2-Lite directory")
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--output", default="cpu_results.json")
    parser.add_argument("--test-only", action="store_true")
    run(parser.parse_args())
