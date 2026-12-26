"""Inference-only CPU routed experts, with 128x128 block-scaled E4M3FN weights."""
import ctypes as C
from pathlib import Path

import torch

ROW_BYTES = 3 * 1408 * 2048 + 3 * 11 * 16 * 4
_routed = C.CDLL(str(Path(__file__).with_name("libfp8.so"))).routed
_routed.argtypes = [C.c_void_p] * 5 + [C.c_int, C.c_int]
_routed.restype = C.c_int


def routed(x, ids, weights, bank, threads):
    """Apply the top-6 experts to FP32 x, rounding inputs and SiLU products to BF16.

    Each expert row stores three row-major FP8 matrices (gate, up, down)
    followed by the corresponding three FP32 dequantization scale grids.
    """
    n = x.size(0)
    if not (1 <= n <= 4096 and 1 <= threads <= 128):
        raise ValueError("Expected 1..4096 tokens and 1..128 CPU threads")
    for t, dtype, shape in (
        (x, torch.float32, (n, 2048)),
        (ids, torch.int64, (n, 6)),
        (weights, torch.float32, (n, 6)),
        (bank, torch.uint8, (64, ROW_BYTES)),
    ):
        if (t.device.type != "cpu" or t.dtype != dtype or t.shape != shape
                or not t.is_contiguous()):
            raise ValueError(f"Expected contiguous CPU {dtype} {shape}, got {t.device} {t.dtype} {t.shape}")
    if bank.data_ptr() % 4:
        raise ValueError("FP32 scale data must be aligned to 4 bytes")
    y = torch.empty_like(x)
    rc = _routed(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), bank.data_ptr(),
                 y.data_ptr(), n, threads)
    if rc == 1:
        raise IndexError("Expert id must be in [0, 63]")
    if rc:
        raise MemoryError("CPU expert workspace allocation failed")
    return y
