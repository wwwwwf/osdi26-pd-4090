"""Ada FP8 x FP8 matmul with [1,128] activation and [128,128] weight scales."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize(X, A, SA):
    block = tl.program_id(0)
    offset = block * 128 + tl.arange(0, 128)
    x = tl.load(X + offset).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), 0), 1.e-10) / 448.
    a = tl.maximum(tl.minimum(x / s, 448.), -448.)
    tl.store(A + offset, a.to(tl.float8e4nv))
    tl.store(SA + block, s)


@triton.jit
def _matmul(A, W, C, SA, SW, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    k = tl.arange(0, 128)
    acc = tl.full((BM, 128), 0, tl.float32)
    for b in range(0, K // 128):
        x = tl.load(A + i[:, None] * K + (b*128 + k[None, :]), mask=i[:, None] < M, other=0.)
        y = tl.load(W + j[:, None] * K + (b*128 + k[None, :]))
        xs = tl.load(SA + i * (K//128) + b, mask=i < M, other=0.)
        ys = tl.load(SW + tl.program_id(1) * (K//128) + b)
        part = tl.dot(x, tl.trans(y), out_dtype=tl.float32)
        acc += part * (xs[:, None] * ys)
    tl.store(C + i[:, None] * N + j[None, :], acc.to(tl.bfloat16), mask=i[:, None] < M)


def quantize(x):
    m, k = x.shape
    assert k % 128 == 0 and x.is_contiguous()
    a = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sa = torch.empty((m, k//128), device=x.device, dtype=torch.float32)
    _quantize[(m * k // 128,)](x, a, sa, num_warps=1)
    return a, sa


def matmul(a, sa, w, sw, ptx=False):
    m, k = a.shape
    n = w.size(0)
    assert a.is_contiguous() and w.is_contiguous() and sw.is_contiguous() and sa.is_contiguous()
    assert w.shape == (n, k) and sw.shape == (n//128, k//128) and sa.shape == (m, k//128)
    assert n % 128 == 0 and k % 128 == 0
    c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    kernel = _matmul[(triton.cdiv(m, 64), n//128)](
        a, w, c, sa, sw, m, n, k, 64, num_stages=3, num_warps=4)
    if ptx:
        opcodes = [line.strip().split(' ')[0] for line in kernel.asm['ptx'].splitlines()
                   if 'mma.sync' in line and 'e4m3' in line]
        if not opcodes:
            raise AssertionError("FP8 mma.sync missing from compiled PTX")
        return c, opcodes[0]
    return c
