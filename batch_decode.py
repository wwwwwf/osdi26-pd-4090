"""Two equal-length requests decoded in a single hybrid forward per step."""
import torch
import torch.nn.functional as F

from engine import H, SCALE, State, ffn, rms, rope_table, rotary


def _attention_pair(x, w, trig, past_a, past_b, length):
    if past_a.shape != (length, 576) or past_b.shape != (length, 576):
        raise ValueError("Both compact KV caches must have the same length in every layer")
    a = rms(x, w["input_layernorm"])
    q0, qr = F.linear(a, w["self_attn.q_proj"]).view(2, 16, 192).split((128, 64), -1)
    q = torch.cat((q0, rotary(qr, trig)), -1).unsqueeze(2)  # [B, heads, 1, 192]
    z, kr = F.linear(a, w["self_attn.kv_a_proj_with_mqa"]).split((512, 64), -1)
    new = torch.cat((rms(z, w["self_attn.kv_a_layernorm"]),
                     rotary(kr[:, None], trig)[:, 0]), -1)
    # One copy for KV append. Flatten only the row-wise projection, then
    # restore the batch dimension before SDPA so requests never attend across rows.
    cache = torch.cat((past_a, new[:1], past_b, new[1:]), 0)
    kn, v = F.linear(cache[:, :512], w["self_attn.kv_b_proj"]).view(2, length+1, 16, 256).chunk(2, -1)
    kv = cache.view(2, length+1, 576)
    k = torch.cat((kn, kv[:, :, None, 512:].expand(-1, -1, 16, -1)), -1)
    v = F.pad(v, (0, 64))
    # Each query is the last position of its own sequence, including its new KV.
    y = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), scale=SCALE)
    y = y[:, :, 0, :128].reshape(2, H)
    return x + F.linear(y, w["self_attn.o_proj"]), kv.unbind(0)


@torch.inference_mode()
def batch_decode(model, token_ids, states, card):
    """Advance exactly two Engine states on the selected logical device.

    Both initial states must already be ready on the caller's CUDA stream.
    The two returned states retain disjoint views into each batched layer's KV.
    """
    if len(token_ids) != 2 or len(states) != 2:
        raise ValueError("Expected one token and one State for each of two requests")
    dev = model.devices[card]
    emb, layers, norm, head = model.weights[card]
    if any(len(s.kv) != len(layers) for s in states):
        raise ValueError("Incorrect number of KV layers")
    length = len(states[0].kv[0])
    with torch.cuda.device(dev):
        ids = torch.as_tensor(token_ids, device=dev, dtype=torch.long).view(2)
        x = F.embedding(ids, emb)
        trig = rope_table(torch.full((2,), length, device=dev, dtype=torch.long))
        caches = [[], []]
        for i, w in enumerate(layers):
            x, pair = _attention_pair(x, w, trig, states[0].kv[i], states[1].kv[i], length)
            caches[0].append(pair[0])
            caches[1].append(pair[1])
            z = rms(x, w["post_attention_layernorm"])
            y = model.cpu_moe(z, w, i) if i else ffn(z, w, "mlp.")
            x = x + y
        logits = F.linear(rms(x, norm), head).float()
        return [State(scores, cache) for scores, cache in zip(logits.unbind(0), caches)]
