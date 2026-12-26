"""CPU-only, inference-only routed experts for the DeepSeek-V2-Lite checkpoint."""

import ctypes as C
from pathlib import Path

import torch

_kernel = C.CDLL(str(Path(__file__).with_name("librouted.so"))).routed
_kernel.argtypes = [C.c_void_p] * 5 + [C.c_int, C.c_int]
_kernel.restype = C.c_int


def routed(x, ids, weights, bank, threads):
    """Return FP32 sum of top-6 routed experts. Shared experts are external."""
    n = x.size(0)
    if not (0 < n <= 4096 and 0 < threads <= 128):
        raise ValueError("Expected 1..4096 tokens and 1..128 CPU threads")
    for t, dtype, shape in (
        (x, torch.float32, (n, 2048)),
        (ids, torch.int64, (n, 6)),
        (weights, torch.float32, (n, 6)),
        (bank, torch.bfloat16, (64, 3 * 1408 * 2048)),
    ):
        if (t.device.type != "cpu" or t.dtype != dtype or t.shape != shape
                or not t.is_contiguous()):
            raise ValueError(f"Expected contiguous CPU {dtype} {shape}, got {t.device} {t.dtype} {t.shape}")
    y = torch.empty_like(x)
    rc = _kernel(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), bank.data_ptr(),
                 y.data_ptr(), n, threads)
    if rc == 1:
        raise IndexError("Expert id must be in [0, 63]")
    if rc:
        raise MemoryError("CPU expert workspace allocation failed")
    return y
