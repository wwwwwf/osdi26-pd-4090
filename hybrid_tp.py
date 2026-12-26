"""Two-rank tensor parallelism for Engine(fp8=True) on its guarded devices.

Each rank handles eight heads and part of every FFN. The 11 intermediate FP8
blocks of each routed expert split 6+5. The hybrid path keeps a single CPU
expert job per MoE layer and adds it on rank zero before the FFN reduction.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from threading import local

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from engine import BF, E, H, I, K, SCALE, State, ffn, rms, rope_table, rotary, route
from fp8_layer.block import matmul, quantize
from pipeline import Exchange, Ring


BLOCK = 128
BOUNDS = (0, 6 * BLOCK, I)


def _row_bytes(width):
    return 3 * H * width + 4 * 3 * (H // BLOCK) * (width // BLOCK)


def _packed_views(rows, width):
    """Byte views of the two projections and their FP32 scale grids."""
    batch = rows.shape[:-1]
    n, b = H * width, H * width // (BLOCK * BLOCK)
    gu, down, gs, ds = rows.split((2 * n, n, 8 * b, 4 * b), -1)
    return (gu.view(*batch, 2, width, H),
            down.view(*batch, H, width),
            gs.view(*batch, 2, width // BLOCK, H // BLOCK, 4),
            ds.view(*batch, H // BLOCK, width // BLOCK, 4))


def _shard_bank(bank, rank):
    """One offline CPU copy. All original weight and scale bits are kept."""
    lo, hi = BOUNDS[rank:rank + 2]
    blocks = slice(lo // BLOCK, hi // BLOCK)
    out = [None]
    for layer in bank[1:]:
        if layer.dtype != torch.uint8 or layer.shape != (E, _row_bytes(I)):
            raise ValueError("HybridTP requires an FP8 Engine")
        shard = torch.empty((E, _row_bytes(hi - lo)), dtype=torch.uint8, pin_memory=True)
        gu, down, gs, ds = _packed_views(layer, I)
        dst = _packed_views(shard, hi - lo)
        dst[0].copy_(gu[:, :, lo:hi])
        dst[1].copy_(down[:, :, lo:hi])
        dst[2].copy_(gs[:, :, blocks])
        dst[3].copy_(ds[:, :, blocks])
        out.append(shard)
    return out


def _shard_layer(w, i, rank):
    # KV-A, layer norms and the router are replicated. Q and KV-B partition
    # whole heads. Only the row-parallel projections need contiguous copies.
    out = w.copy()
    prefix = "mlp.shared_experts." if i else "mlp."
    for key in ("self_attn.q_proj", "self_attn.kv_b_proj",
                prefix + "gate_proj", prefix + "up_proj"):
        out[key] = w[key].chunk(2, 0)[rank]
    for key in ("self_attn.o_proj", prefix + "down_proj"):
        out[key] = w[key].chunk(2, 1)[rank].contiguous()
    return out


def _attention(x, w, trig, past):
    a = rms(x, w["input_layernorm"])
    q0, qr = F.linear(a, w["self_attn.q_proj"]).view(-1, 8, 192).split((128, 64), -1)
    q = torch.cat((q0, rotary(qr, trig)), -1)
    z, kr = F.linear(a, w["self_attn.kv_a_proj_with_mqa"]).split((512, 64), -1)
    cache = torch.cat((rms(z, w["self_attn.kv_a_layernorm"]),
                       rotary(kr[:, None], trig)[:, 0]), -1)
    if past is not None:
        cache = torch.cat((past, cache))
    kn, v = F.linear(cache[:, :512], w["self_attn.kv_b_proj"]).view(-1, 8, 256).chunk(2, -1)
    k = torch.cat((kn, cache[:, None, 512:].expand(-1, 8, -1)), -1)
    v = F.pad(v, (0, 64))

    def heads(t):
        return t.transpose(0, 1).unsqueeze(0)

    opts = {}
    if len(q) > 1:
        if len(q) == len(k):
            opts["is_causal"] = True
        else:
            opts["attn_mask"] = causal_lower_right(len(q), len(k))
    y = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), scale=SCALE, **opts)
    y = y[0, :, :, :128].transpose(0, 1).reshape(-1, H // 2)
    return F.linear(y, w["self_attn.o_proj"]), cache


def _expert(x, matrix, width):
    gu, down, gs, ds = _packed_views(matrix, width)
    gu = gu.view(torch.float8_e4m3fn).view(2 * width, H)
    gs = gs.view(torch.float32).view(2 * width // BLOCK, H // BLOCK)
    gate, up = matmul(*quantize(x), gu, gs).chunk(2, -1)
    hidden = F.silu(gate) * up
    return matmul(*quantize(hidden), down.view(torch.float8_e4m3fn),
                  ds.view(torch.float32).squeeze(-1))


def _moe(x, w, ring, layer, width):
    weights, ids = route(x, w)
    order = ids.flatten().argsort()
    rows = order // K
    scale = weights.flatten().index_select(0, order).unsqueeze(1)
    ends = torch.zeros(E, dtype=torch.int32, device=x.device)
    ends.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten(), dtype=torch.int32))
    offsets = [0] + ends.cumsum(0).tolist()
    total = torch.zeros_like(x, dtype=torch.float32)
    for e in ring.part:
        slot, matrix = ring.acquire(layer, e)
        lo, hi = offsets[e:e+2]
        if lo < hi:
            idx = rows[lo:hi]
            y = _expert(x.index_select(0, idx), matrix, width)
            total.index_add_(0, idx, y.float() * scale[lo:hi])
        ring.release(slot)
    return total.to(BF)


class _Cache(list):
    """Expose rank zero as a normal Engine KV list and retain rank one's copy."""
    def __init__(self, first, second):
        super().__init__(first)
        self.second = second


class HybridTP:
    @torch.inference_mode()
    def __init__(self, m):
        if len(m.devices) != 2:
            raise ValueError("HybridTP needs two visible GPUs")
        self.model = m
        self.callers = local()
        self.layers = []
        self.banks = []
        for rank, dev in enumerate(m.devices):
            with torch.cuda.device(dev):
                self.layers.append([_shard_layer(w, i, rank)
                                    for i, w in enumerate(m.weights[rank][1])])
                torch.cuda.current_stream().synchronize()
            self.banks.append(_shard_bank(m.bank, rank))

    @torch.inference_mode()
    def _rank(self, rank, ids, kind, past, cp, stream):
        try:
            dev = self.model.devices[rank]
            with torch.cuda.device(dev), torch.cuda.stream(stream):
                emb, _, norm, head = self.model.weights[rank]
                ids = torch.as_tensor(ids, device=dev, dtype=torch.long).view(-1)
                start = 0 if past is None else len(past[0])
                trig = rope_table(torch.arange(start, start + len(ids), device=dev))
                x = F.embedding(ids, emb)
                kv = []
                width = BOUNDS[rank+1] - BOUNDS[rank]
                # Both ranks process all 64 experts, each with disjoint weights.
                slots = 2 if len(ids) > 50 * 1024 else E
                manager = (nullcontext() if kind == "hybrid" else
                           Ring(self.banks[rank], 0, 1, slots))
                with manager as ring:
                    for i, w in enumerate(self.layers[rank]):
                        y, cache = _attention(x, w, trig, None if past is None else past[i])
                        kv.append(cache)
                        x = x + (y + cp.swap(rank, y, "attention"))
                        z = rms(x, w["post_attention_layernorm"])
                        if not i:
                            y = ffn(z, w, "mlp.")
                        elif kind == "hybrid" and rank == 0:
                            # cpu_moe overlaps the CPU job with this rank's shared shard.
                            y = self.model.cpu_moe(z, w, i)
                        else:
                            y = ffn(z, w, "mlp.shared_experts.")
                            if ring is not None:
                                y = y + _moe(z, w, ring, i, width)
                        x = x + (y + cp.swap(rank, y, "ffn"))
                logits = F.linear(rms(x[-1:], norm), head)[0].float() if rank == 0 else None
                stream.synchronize()
                return State(logits, kv)
        except BaseException:
            cp.barrier.abort()
            raise

    @torch.inference_mode()
    def run(self, ids, kind="slp", past=None):
        if kind not in ("slp", "hybrid"):
            raise ValueError("Expected slp or hybrid")
        # Never interleave jobs for different requests on a single two-worker
        # pool. Otherwise both workers could block waiting for queued peers.
        caller = self.callers
        if not hasattr(caller, "pool"):
            caller.streams = [torch.cuda.Stream(device=d) for d in self.model.devices]
            caller.pool = ThreadPoolExecutor(max_workers=2)
        if past is None:
            caches = (None, None)
        elif isinstance(past, _Cache):
            caches = (past, past.second)
        else:
            # Allow a common teacher-forced prefix from a single-rank Engine.
            packed = torch.stack(past).cpu()
            caches = [past if past[0].device == d else list(packed.to(d).unbind())
                      for d in self.model.devices]
        cp = Exchange()
        jobs = [caller.pool.submit(self._rank, r, ids, kind, caches[r], cp, caller.streams[r])
                for r in range(2)]
        wait(jobs)
        first, second = [job.result() for job in jobs]
        return State(first.logits, _Cache(first.kv, second.kv), cp.payload)

    def decode(self, token, state):
        return self.run([token], "hybrid", past=state.kv)
