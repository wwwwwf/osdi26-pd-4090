"""Run a real greedy request, including cache transfer from P to D."""
from settings import guard, tokenizer, tokens
from engine import Engine
import argparse
import json
from pathlib import Path
import time
import torch


def generate(m, ids, mode, limit):
    card = len(m.devices) - 1
    if mode == "auto":
        if len(ids) <= 16:
            mode = "hybrid"
        elif len(ids) >= 16384 and card:
            mode = "dslp"
        else:
            mode = "slp"
    t0 = time.perf_counter()
    tail = []
    if mode in ("dslp", "standard"):
        if not card or len(ids) < 4:
            raise ValueError("Distributed prefill requires two GPUs and >= 4 tokens")
        end = len(ids) // 4 * 4
        ids, tail = ids[:end], ids[end:]
    if mode == "hybrid":
        state = None
        for pos in range(0, len(ids), 256):
            state = m.forward(ids[pos:pos+256], "hybrid", card, past=state.kv if state else None)
    else:
        state = m.prefill(ids, mode)
    token = int(state.logits.argmax())
    t_first = time.perf_counter()
    t1 = time.perf_counter()
    state = state.handoff(m.devices[card])
    torch.cuda.synchronize(card)
    transfer_s = time.perf_counter() - t1
    if tail:
        # Finish incomplete stripes on D without padding or dropping prompt tokens.
        state = m.forward(tail, "hybrid", card, past=state.kv)
        token = int(state.logits.argmax())
        t_first = time.perf_counter()
    output = [token]
    t2 = time.perf_counter()
    while len(output) < limit and output[-1] != 100001:
        state = m.decode(output[-1], state, card)
        output.append(int(state.logits.argmax()))
    t3 = time.perf_counter()
    return dict(mode=mode, physical=m.physical, n=len(ids)+len(tail), tail=len(tail),
                ttft_s=t_first-t0, transfer_s=transfer_s,
                tpot_ms=1000*(t3-t2)/(len(output)-1) if len(output)>1 else None,
                total_s=t3-t0, ids=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--file", type=Path)
    p.add_argument("--mode", default="auto", choices=["auto","slp","dslp","hybrid","serial","standard"])
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--threads", type=int, default=24)
    args = p.parse_args()
    guard()
    tok = tokenizer()
    text = args.file.read_text(encoding="utf-8") if args.file else args.prompt
    inputs = tokens(tok, text)
    if args.tokens <= 0 or len(inputs) + args.tokens > 163840:
        p.error("Invalid output length or context above 163840")
    m = Engine(threads=args.threads, fp8=args.fp8)
    result = generate(m, inputs, args.mode, args.tokens)
    result.update(text=tok.decode(result["ids"]), fp8=args.fp8)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
