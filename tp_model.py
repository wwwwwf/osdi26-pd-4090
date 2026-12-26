"""GPU-resident DeepSeek-V2-Lite for one replica or two tensor-parallel ranks.

The caller initializes the NCCL group and gives both ranks the same inputs.
Only MQA, norms, routing, embeddings and the output vocabulary are replicated.
The compact KV and logits are available on each rank after the forward.
"""

from contextlib import ExitStack
import json
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention.bias import causal_lower_right

from engine import BF, E, H, I, K, L, SCALE, State, rms, rope_table, rotary, route
from settings import MODEL, guard


class TPModel:
    def __init__(self, rank, device, world=2):
        physical = guard()
        if world not in (1, 2) or rank not in (0, 1):
            raise ValueError("Expected a single replica or two tensor-parallel ranks")
        if world > 1 and (not dist.is_initialized() or dist.get_world_size() != world
                          or dist.get_rank() != rank or dist.get_backend() != "nccl"):
            raise ValueError("Initialize the matching NCCL group before TPModel")
        self.world = world
        self.rank = rank if world > 1 else 0
        self.heads = 16 // world
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            uid = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[torch.cuda.current_device()]
            if str(torch.cuda.get_device_properties(self.device).uuid) != uid[4:]:
                raise ValueError("CUDA UUID order mismatch")
            # vLLM 0.12 NVML queries parse UUID masks as integers. Its
            # classmethods need the already-verified physical ordinals.
            # Leave CUDA_VISIBLE_DEVICES and CUDA's logical order unchanged.
            from vllm.platforms import current_platform
            type(current_platform).device_id_to_physical_device_id = staticmethod(
                lambda device_id: physical[device_id])
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
            self.fused_experts = fused_experts
            self._load()
            torch.cuda.current_stream().synchronize()

    @torch.no_grad()
    def _load(self):
        cfg = json.loads((MODEL / "config.json").read_text())
        keys = ("hidden_size", "moe_intermediate_size", "num_hidden_layers",
                "n_routed_experts", "num_experts_per_tok", "kv_lora_rank",
                "num_attention_heads", "first_k_dense_replace", "n_shared_experts",
                "norm_topk_prob", "routed_scaling_factor", "intermediate_size")
        if (tuple(cfg[k] for k in keys) != (H, I, L, E, K, 512, 16, 1, 2, False, 1., 10944)
                or cfg["rope_scaling"]["factor"] != 40):
            raise ValueError("Expected the original DeepSeek-V2-Lite checkpoint")
        index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        self.layers = []
        with ExitStack() as stack:
            shards = {f: stack.enter_context(safe_open(MODEL / f, framework="pt", device="cpu"))
                      for f in set(index.values())}

            def read(name, dim=None):
                key = name + ".weight"
                t = shards[index[key]].get_tensor(key)
                if t.dtype != BF:
                    raise ValueError(f"Expected BF16 in {key}")
                if dim is not None:
                    if t.size(dim) % self.world:
                        raise ValueError(f"Uneven shard in {key}")
                    t = t.chunk(self.world, dim)[self.rank]
                # Slice before H2D, especially for down_proj and o_proj.
                return t.contiguous()

            self.emb, self.norm, self.head = (
                read(name).to(self.device) for name in ("model.embed_tokens", "model.norm", "lm_head"))
            for i in range(L):
                p = f"model.layers.{i}."
                w = {name: read(p + name, dim).to(self.device) for name, dim in (
                    ("input_layernorm", None), ("post_attention_layernorm", None),
                    ("self_attn.q_proj", 0), ("self_attn.kv_a_proj_with_mqa", None),
                    ("self_attn.kv_a_layernorm", None), ("self_attn.kv_b_proj", 0),
                    ("self_attn.o_proj", 1))}
                dense = p + ("mlp.shared_experts." if i else "mlp.")
                w["gu"] = torch.cat([read(dense + name + "_proj", 0)
                                     for name in ("gate", "up")]).to(self.device)
                w["down"] = read(dense + "down_proj", 1).to(self.device)
                if i:
                    w["mlp.gate"] = read(p + "mlp.gate").float().to(self.device)
                    width = I // self.world
                    gu = torch.empty((E, 2 * width, H), dtype=BF)
                    down = torch.empty((E, H, width), dtype=BF)
                    for e in range(E):
                        ep = p + f"mlp.experts.{e}."
                        gu[e, :width].copy_(read(ep + "gate_proj", 0))
                        gu[e, width:].copy_(read(ep + "up_proj", 0))
                        down[e].copy_(read(ep + "down_proj", 1))
                    w["w1"], w["w2"] = gu.to(self.device), down.to(self.device)
                    del gu, down
                self.layers.append(w)

    def _sum(self, y):
        if self.world > 1:
            dist.all_reduce(y)
        return y

    def _attend(self, q, new, w, past, batch):
        """One prompt or a batch of equal-length decode requests, independently."""
        h = self.heads
        q = q.view(batch, -1, h, 192)
        if past:
            cache = torch.cat([t for pair in zip(past, new.chunk(batch)) for t in pair])
        else:
            cache = new
        kv = cache.view(batch, -1, 576)
        kn, v = F.linear(cache[:, :512], w["self_attn.kv_b_proj"]).view(
            batch, -1, h, 256).chunk(2, -1)
        k = torch.cat((kn, kv[:, :, None, 512:].expand(-1, -1, h, -1)), -1)
        v = F.pad(v, (0, 64))
        opts = {}
        if q.size(1) > 1:
            if past:
                opts["attn_mask"] = causal_lower_right(q.size(1), k.size(1))
            else:
                opts["is_causal"] = True
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=SCALE, **opts)
        y = y[..., :128].transpose(1, 2).reshape(-1, h * 128)
        return y, kv.unbind(0)

    def _attention(self, x, w, trig, groups, layer):
        a = rms(x, w["input_layernorm"])
        q0, qr = F.linear(a, w["self_attn.q_proj"]).view(-1, self.heads, 192).split((128, 64), -1)
        q = torch.cat((q0, rotary(qr, trig)), -1)
        z, kr = F.linear(a, w["self_attn.kv_a_proj_with_mqa"]).split((512, 64), -1)
        new = torch.cat((rms(z, w["self_attn.kv_a_layernorm"]),
                         rotary(kr[:, None], trig)[:, 0]), -1)
        outputs, caches = [], []
        # Expand the compact KV for one group at a time. No cross-request
        # attention mask and no persistent expanded KV are needed.
        for rows, states in groups:
            past = [s.kv[layer] for s in states]
            out, kv = self._attend(q[rows], new[rows], w, past, len(states) or 1)
            outputs.append(out)
            caches.extend(kv)
        y = torch.cat(outputs) if len(outputs) > 1 else outputs[0]
        return x + self._sum(F.linear(y, w["self_attn.o_proj"])), caches

    def _ids(self, ids):
        if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], torch.Tensor):
            ids = torch.stack(ids)
        return torch.as_tensor(ids, device=self.device, dtype=torch.long).view(-1)

    @torch.inference_mode()
    def _forward(self, prompt=None, past=None, tokens=None, states=()):
        start = len(states[0].kv[0]) if states else 0
        if any(len(s.kv) != L or len(s.kv[0]) != start for s in states):
            raise ValueError("decode_many requires equal-length states")
        with torch.cuda.device(self.device):
            # Layout: prompt chunk, then one row per decode request. Thus
            # the last 'batch' rows contain each request's final hidden state.
            groups = []
            batch = len(states) + int(prompt is not None)
            if prompt is not None:
                ids = self._ids(prompt)
                if not len(ids):
                    raise ValueError("Empty prompt")
                offset = len(past.kv[0]) if past is not None else 0
                pos = torch.arange(offset, offset + len(ids), device=self.device)
                groups.append((slice(0, len(ids)), [] if past is None else [past]))
            if tokens is not None:
                d_ids = self._ids(tokens)
                if not states or len(d_ids) != len(states):
                    raise ValueError("Expected one token per state")
                d_pos = torch.full((len(states),), start, device=self.device, dtype=torch.long)
                groups.append((slice(-len(states), None), states))
                if prompt is None:
                    ids, pos = d_ids, d_pos
                else:
                    ids, pos = torch.cat((ids, d_ids)), torch.cat((pos, d_pos))
            trig = rope_table(pos)
            x = F.embedding(ids, self.emb)
            caches = [[] for _ in range(batch)]
            for i, w in enumerate(self.layers):
                x, kv = self._attention(x, w, trig, groups, i)
                for cache, rows in zip(caches, kv):
                    cache.append(rows)
                z = rms(x, w["post_attention_layernorm"])
                g, u = F.linear(z, w["gu"]).chunk(2, -1)
                y = F.linear(F.silu(g) * u, w["down"])
                if i:
                    probs, experts = route(z, w)
                    y = y + self.fused_experts(z, w["w1"], w["w2"], probs, experts.int())
                x = x + self._sum(y)
            logits = F.linear(rms(x[-batch:], self.norm), self.head).float()
            return [State(scores, cache) for scores, cache in zip(logits.unbind(), caches)]

    def prefill(self, ids, past=None):
        """Process one prompt, optionally continuing a previous State."""
        return self._forward(prompt=ids, past=past)[0]

    def decode(self, token, state):
        return self._forward(tokens=token, states=[state])[0]

    def decode_many(self, tokens, states):
        """Advance a batch of equal-length states by one token each."""
        return self._forward(tokens=tokens, states=states)

    def mixed(self, ids, tokens, states, past=None):
        """One prompt chunk plus one step for each equal-length decode request.

        Both phases share Q/KV-A, output projection, FFN, routing and both
        collective calls per layer. Return (new_prompt_state, new_decode_states).
        """
        result = self._forward(prompt=ids, past=past, tokens=tokens, states=states)
        return result[0], result[1:]
