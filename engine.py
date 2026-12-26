"""DeepSeek-V2-Lite BF16 inference. One pinned bank, three execution paths."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import math
import json
import os

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right
from safetensors import safe_open

from settings import MODEL, guard
from pipeline import Ring, Exchange

BF = torch.bfloat16
H, I, L, E, K = 2048, 1408, 27, 64, 6
SCALE = (1 + 0.1 * 0.707 * math.log(40)) ** 2 / math.sqrt(192)


def load_weights(pack_device=None):
    """Read each checkpoint tensor exactly once into its final host layout."""
    cfg = json.loads((MODEL / "config.json").read_text())
    expected = (H, I, L, E, K, 512, 16, 1, 2, False, 1.0)
    keys = ("hidden_size", "moe_intermediate_size", "num_hidden_layers",
            "n_routed_experts", "num_experts_per_tok", "kv_lora_rank",
            "num_attention_heads", "first_k_dense_replace", "n_shared_experts",
            "norm_topk_prob", "routed_scaling_factor")
    if tuple(cfg[k] for k in keys) != expected or cfg["rope_scaling"]["factor"] != 40:
        raise ValueError("Only the stock DeepSeek-V2-Lite checkpoint is supported")
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    bank, dense = [None], {}
    with ExitStack() as ctx:
        shards = {f: ctx.enter_context(safe_open(MODEL / f, framework="pt", device="cpu"))
                  for f in set(index.values())}

        def read(name):
            t = shards[index[name]].get_tensor(name)
            assert t.dtype == BF
            return t

        for key in index:
            if ".experts." not in key:
                dense[key.removesuffix(".weight")] = read(key).clone()
        for i in range(1, L):
            layer = torch.empty((E, 3 * H * I), dtype=BF, pin_memory=True)
            for e in range(E):
                prefix = f"model.layers.{i}.mlp.experts.{e}."
                for dst, name in zip(layer[e].chunk(3), ["gate", "up", "down"]):
                    dst.copy_(read(prefix + name + "_proj.weight").view(-1))
            if pack_device is not None:
                from fp8_layer.real import pack
                layer = pack(layer, pack_device)
            bank.append(layer)
            if i % 6 == 0:
                print(f"pinned {i}/{L-1} MoE layers", flush=True)
    return bank, dense


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w


def rope_table(pos):
    # Original checkpoint YaRN frequency ramp and equal mscale ratio.
    def boundary(rotations):
        return 32 * math.log(4096 / (2 * math.pi * rotations)) / math.log(10000)

    low, high = math.floor(boundary(32)), math.ceil(boundary(1))
    j = torch.arange(32, device=pos.device, dtype=torch.float32)
    base = 10000 ** (j / 32)
    ramp = ((j - low) / (high - low)).clamp(0, 1)
    phase = torch.outer(pos.float(), ramp / (40 * base) + (1 - ramp) / base)
    return phase.cos().to(BF)[:, None], phase.sin().to(BF)[:, None]


def rotary(x, trig):
    c, s = trig
    a, b = x[..., ::2], x[..., 1::2]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def attention(x, w, trig, past, cp, rank):
    a = rms(x, w["input_layernorm"])
    q0, qr = F.linear(a, w["self_attn.q_proj"]).view(-1, 16, 192).split((128, 64), -1)
    q = torch.cat((q0, rotary(qr, trig)), -1)
    z, kr = F.linear(a, w["self_attn.kv_a_proj_with_mqa"]).split((512, 64), -1)
    cache = torch.cat((rms(z, w["self_attn.kv_a_layernorm"]),
                       rotary(kr[:, None], trig)[:, 0]), -1)
    if cp:
        # rank 0 holds stripes 0,3; rank 1 holds 1,2. Exchange latent KV only.
        ab = cp.gather(rank, cache, "latent_kv").chunk(4)
        cache = torch.cat((ab[0], ab[2], ab[3], ab[1]))
    elif past is not None:
        cache = torch.cat((past, cache))
    # Expand KV on demand for SDPA. Persistent cache is 576 scalars/token/layer.
    kn, v = F.linear(cache[:, :512], w["self_attn.kv_b_proj"]).view(-1, 16, 256).chunk(2, -1)
    k = torch.cat((kn, cache[:, None, 512:].expand(-1, 16, -1)), -1)
    v = F.pad(v, (0, 64))

    def attend(query, end):
        def heads(t):
            return t.transpose(0, 1).unsqueeze(0)
        if query.size(0) == 1:
            opts = {}
        elif query.size(0) == end:
            opts = {"is_causal": True}
        else:
            opts = {"attn_mask": causal_lower_right(len(query), end)}
        y = F.scaled_dot_product_attention(heads(query), heads(k[:end]), heads(v[:end]),
                                           scale=SCALE, **opts)
        return y[0, :, :, :128].transpose(0, 1).reshape(-1, H)
    if cp:
        block = len(q) // 2
        y = torch.cat((attend(q[:block], (rank + 1) * block),
                       attend(q[block:], (4 - rank) * block)))
    else:
        y = attend(q, len(k))
    return x + F.linear(y, w["self_attn.o_proj"]), cache


def ffn(x, w, prefix):
    gate = F.linear(x, w[prefix + "gate_proj"])
    up = F.linear(x, w[prefix + "up_proj"])
    return F.linear(F.silu(gate) * up, w[prefix + "down_proj"])


def route(x, w):
    scores = F.linear(x.float(), w["mlp.gate"]).softmax(-1)
    return scores.topk(K, sorted=False)


def standard_moe(x, w, ring, layer, cp, rank):
    """Conventional two-rank EP. Send one row per remote assignment.

    Each peer sorts by global expert, keeps a record of its own permutation
    and sends the remote hidden rows plus the expert id. Combine returns
    unweighted BF16 rows in the same order. No padding or dropped tokens.
    """
    weights, ids = route(x, w)
    eid, order = ids.flatten().sort()
    # Expert ids are 0..63 and exact in BF16.
    split = int(torch.searchsorted(eid, E // 2))
    left, right = slice(0, split), slice(split, None)
    local, remote = (left, right) if rank == 0 else (right, left)
    src = x.index_select(0, order // K)
    send = torch.cat((src[remote], eid[remote].to(BF)[:, None]), -1)
    recv = cp.swap(rank, send, "dispatch")
    all_src = torch.cat((src[local], recv[:, :-1]))
    all_ids = torch.cat((eid[local], recv[:, -1].long()))
    perm = all_ids.argsort()
    offsets = [0] + torch.bincount(all_ids, minlength=E).cumsum(0).tolist()
    outputs = torch.empty_like(all_src)
    for e in ring.part:
        slot, matrix = ring.acquire(layer, e)
        lo, hi = offsets[e:e+2]
        if lo < hi:
            rows = perm[lo:hi]
            values = apply_expert(all_src.index_select(0, rows), matrix)
            outputs.index_copy_(0, rows, values)
        ring.release(slot)
    length = len(src[local])
    returned = cp.swap(rank, outputs[length:], "combine")
    joined = torch.empty_like(src)
    joined[order[local]] = outputs[:length]
    joined[order[remote]] = returned
    return (joined.view(-1, K, H).float() * weights[:, :, None]).sum(1).to(BF)


def apply_expert(src, matrix):
    if matrix.dtype == torch.uint8:
        from fp8_layer.real import expert
        return expert(src, matrix)
    g, u = F.linear(src, matrix[:2*H*I].view(2*I, H)).chunk(2, -1)
    return F.linear(F.silu(g) * u, matrix[2*H*I:].view(H, I))


def gpu_moe(x, w, ring, layer, cp, rank):
    full = cp.gather(rank, x, "dispatch") if cp else x
    weights, ids = route(full, w)
    order = ids.flatten().argsort()
    rows = order // K
    scale = weights.flatten().index_select(0, order).unsqueeze(1)
    ends = torch.zeros(E, dtype=torch.int32, device=x.device)
    ends.scatter_add_(0, ids.flatten(), torch.ones_like(ids.flatten(), dtype=torch.int32))
    offsets = [0] + ends.cumsum(0).tolist()
    total = torch.zeros_like(full, dtype=torch.float32)
    for e in ring.part:
        slot, matrix = ring.acquire(layer, e)
        lo, hi = offsets[e:e+2]
        if lo < hi:
            idx = rows[lo:hi]
            src = full.index_select(0, idx)
            y = apply_expert(src, matrix)
            total.index_add_(0, idx, y.float() * scale[lo:hi])
        ring.release(slot)
    if cp:
        total = cp.reduce_scatter(rank, total)
    return total.to(BF)


@dataclass
class State:
    logits: torch.Tensor
    kv: list
    payload: object = None

    def handoff(self, dst):
        if self.logits.device == dst:
            return self
        # Explicit host path for machines without peer access, one packed transfer.
        packed = torch.stack(self.kv)
        host = torch.empty_like(packed, device="cpu", pin_memory=True)
        host.copy_(packed)
        out = host.to(dst, non_blocking=True)
        return State(self.logits.cpu().to(dst), list(out.unbind()))


class Engine:
    def __init__(self, threads=24, fp8=False):
        self.physical = guard()
        self.devices = [torch.device("cuda", i) for i in range(len(self.physical))]
        if torch.cuda.device_count() != len(self.devices):
            raise ValueError("Device mask failed")
        for i, uid in enumerate(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
            if str(torch.cuda.get_device_properties(i).uuid) != uid[4:]:
                raise ValueError("CUDA UUID order mismatch")
        self.threads = threads
        self.cpu = ThreadPoolExecutor(max_workers=1)
        self.ranks = ThreadPoolExecutor(max_workers=2)
        if fp8:
            from cpu import routed
        else:
            from decode_cpu import routed
        self.routed = routed
        self.bank, dense = load_weights(self.devices[0] if fp8 else None)
        self.weights = []
        for dev in self.devices:
            with torch.cuda.device(dev):
                gpu = {k: v.to(dev) for k, v in dense.items()}
                layers = []
                for i in range(L):
                    prefix = f"model.layers.{i}."
                    w = {k[len(prefix):]:v for k,v in gpu.items() if k.startswith(prefix)}
                    if i:
                        w["mlp.gate"] = w["mlp.gate"].float()
                    layers.append(w)
                self.weights.append((gpu["model.embed_tokens"], layers, gpu["model.norm"], gpu["lm_head"]))
                torch.cuda.synchronize()
        print("Engine ready, physical cards", self.physical, "threads", threads)

    def cpu_moe(self, x, w, i):
        weight, ids = route(x, w)
        packed = torch.cat((x.float(), ids.float(), weight), -1).cpu()
        src, eid, scale = packed.split([H, K, K], -1)
        job = self.cpu.submit(self.routed, src.contiguous(), eid.long().contiguous(),
                              scale.contiguous(), self.bank[i], self.threads)
        shared = ffn(x, w, "mlp.shared_experts.")
        return shared + job.result().to(device=x.device, dtype=BF)

    @torch.inference_mode()
    def forward(self, ids, mode="slp", card=0, past=None, slots=None, cp=None, rank=0):
        dev = self.devices[card]
        with torch.cuda.device(dev):
            emb, layers, norm, head = self.weights[card]
            ids = torch.as_tensor(ids, device=dev, dtype=torch.long).view(-1)
            start = 0 if past is None else len(past[0])
            pos = torch.arange(start, start + len(ids), device=dev)
            if cp:
                assert start == 0 and len(ids) % 4 == 0
                stripes = pos.chunk(4)
                pos = torch.cat((stripes[rank], stripes[3-rank]))
                ids = ids.index_select(0, pos)
            trig = rope_table(pos)
            x = F.embedding(ids, emb)
            kv = []
            world = 2 if cp else 1
            if slots is None:
                slots = 2 if len(ids) * world > 50 * 1024 else E // world
            if not 1 <= slots <= E:
                raise ValueError("slots must be 1..64")
            manager = (nullcontext() if mode == "hybrid" else
                       Ring(self.bank, rank, world, slots, mode == "serial"))
            with manager as ring:
                for i, w in enumerate(layers):
                    x, cache = attention(x, w, trig, past[i] if past is not None else None, cp, rank)
                    kv.append(cache)
                    z = rms(x, w["post_attention_layernorm"])
                    if not i:
                        y = ffn(z, w, "mlp.")
                    elif mode == "hybrid":
                        y = self.cpu_moe(z, w, i)
                    else:
                        shared = ffn(z, w, "mlp.shared_experts.")
                        op = standard_moe if mode == "standard" else gpu_moe
                        y = op(z, w, ring, i, cp, rank) + shared
                    x = x + y
            logits = F.linear(rms(x[-1:], norm), head)[0].float() if rank == 0 else None
            return State(logits, kv)

    def _rank(self, ids, slots, cp, rank, mode):
        try:
            with torch.cuda.device(rank), torch.cuda.stream(torch.cuda.Stream(device=rank)):
                res = self.forward(ids, mode, card=rank, slots=slots, cp=cp, rank=rank)
                torch.cuda.current_stream().synchronize()
                return res if rank == 0 else None
        except BaseException:
            cp.barrier.abort()
            raise

    def prefill(self, ids, mode="slp", slots=None, card=0):
        if mode in ("serial", "slp", "hybrid"):
            return self.forward(ids, mode, card, slots=slots)
        if mode not in ("dslp", "standard") or len(self.devices) < 2:
            raise ValueError("DSLP requires two visible GPUs")
        if len(ids) % 4:
            raise ValueError("Zigzag DSLP requires token count divisible by four")
        cp = Exchange()
        jobs = [self.ranks.submit(self._rank, ids, slots, cp, rank, mode) for rank in range(2)]
        result = jobs[0].result()
        jobs[1].result()
        result.payload = cp.payload
        return result

    def decode(self, token, state, card):
        return self.forward([token], "hybrid", card, past=state.kv)
