"""Block FP8 conversion and routed FFN for the DeepSeek-V2-Lite checkpoint."""

import torch
import torch.nn.functional as F

from .block import matmul, quantize


_D, _H, _E, _B = 2048, 1408, 64, 128
_W = 3 * _D * _H
_ROW = _W + 4 * (_W // (_B * _B))
_CUT = 2 * _D * _H
_FP8 = torch.float8_e4m3fn


@torch.no_grad()
def pack(layer, device):
    """Pack a CPU BF16 [64, 3*1408*2048] layer on the selected CUDA device.

    Each pinned CPU uint8 output row holds the three row-major E4M3FN matrices
    (gate, up, down) followed by their row-major FP32 dequantization multipliers.
    Every 128x128 weight block has one multiplier. The caller can reuse the
    source immediately after return and transfer packed rows asynchronously.
    """
    if (layer.shape != (_E, _W) or layer.dtype != torch.bfloat16 or
            not layer.is_contiguous() or layer.device.type != "cpu"):
        raise ValueError(f"Expected contiguous CPU BF16 [{_E}, {_W}]")
    if torch.device(device).type != "cuda":
        raise ValueError("GPU quantization requires the selected CUDA device")
    host = torch.empty((_E, _ROW), dtype=torch.uint8, device="cpu", pin_memory=True)
    batch = 4
    with torch.cuda.device(device):
        buf = torch.empty((batch, _ROW), dtype=torch.uint8, device=device)
        scales = buf[:, _W:].view(torch.float32)
        for lo in range(0, _E, batch):
            src = layer[lo:lo + batch].to(device=device, non_blocking=True)
            # The gate/up boundary falls on a complete block row (1408 = 11*128).
            for offset, n, k in ((0, 2 * _H, _D), (_CUT, _D, _H)):
                end = offset + n * k
                v = src[:, offset:end].view(batch, n // _B, _B, k // _B, _B).float()
                s = v.abs().amax((2, 4)).clamp_min_(1.e-10).div_(448.)
                v.div_(s[:, :, None, :, None]).clamp_(-448., 448.)
                buf[:, offset:end].view(_FP8).copy_(v.reshape(batch, -1))
                scales[:, offset // (_B * _B):end // (_B * _B)].copy_(s.flatten(1))
            host[lo:lo + batch].copy_(buf, non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
    return host


def expert(x, matrix):
    """Apply one GPU-resident packed expert to contiguous BF16 [N, 2048].

    Matrix is one contiguous uint8 row returned by pack, transferred to x.device.
    The two GEMMs use dynamic 1x128 activation scales, FP8 tensor-core inputs,
    FP32 accumulation and BF16 outputs. The return shape is [N, 2048].
    The calling stream must already have waited for the packed weight transfer.
    """
    if (x.ndim != 2 or x.size(1) != _D or x.dtype != torch.bfloat16 or
            not x.is_cuda or not x.is_contiguous() or matrix.device != x.device or
            matrix.shape != (_ROW,) or matrix.dtype != torch.uint8 or
            not matrix.is_contiguous()):
        raise ValueError(f"Expected CUDA BF16 [N, {_D}] and uint8 [{_ROW}] on the same GPU")
    if x.size(0) == 0:
        return torch.empty_like(x)
    w = matrix[:_W].view(_FP8)
    s = matrix[_W:].view(torch.float32)
    gu = w[:_CUT].view(2 * _H, _D)
    gs = s[:_CUT // (_B * _B)].view(2 * _H // _B, _D // _B)
    down = w[_CUT:].view(_D, _H)
    ds = s[_CUT // (_B * _B):].view(_D // _B, _H // _B)
    with torch.cuda.device(x.device):
        gate, up = matmul(*quantize(x), gu, gs).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        return matmul(*quantize(hidden), down, ds)
