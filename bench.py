"""Experiments corresponding to §4.2, §4.3 and §4.5, plus output checks."""
from settings import guard, tokenizer, tokens, PASSAGE
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier
import time

import torch
import torch.nn.functional as F
from engine import Engine

clock = time.perf_counter


class Bench:
    def __init__(self, args):
        cards = guard()
        assert len(cards) == 2
        self.args = args
        self.tok = tokenizer()
        self.base = tokens(self.tok, PASSAGE)[1:]
        self.out = Path("results") / (args.out + ".jsonl")
        self.f = self.out.open("x", encoding="utf-8")
        self.log("config", args=vars(args), physical=cards,
                 torch=torch.__version__, cuda=torch.version.cuda, model="deepseek-ai/DeepSeek-V2-Lite",
                 affinity=sorted(os.sched_getaffinity(0)))
        t = clock()
        self.model = Engine(threads=args.threads, fp8=args.fp8)
        self.log("load", seconds=clock()-t)
        self.ref = torch.load('results/oracle.pt', weights_only=True) if args.check else []
        self.pool = ThreadPoolExecutor(max_workers=3)

    def log(self, kind, **values):
        line = json.dumps(dict(kind=kind, **values), ensure_ascii=False, allow_nan=False)
        print(line[:380], flush=True)
        print(line, file=self.f, flush=True)

    def prompt(self, n):
        return [100000] + (self.base * (n // len(self.base) + 1))[:n-1]

    def compare(self):
        # Teacher forcing separates per-step score drift from accumulated sampling drift.
        for i, ref in enumerate(self.ref):
            a = self.model.prefill(ref["ids"], "slp")
            s = a.handoff(self.model.devices[1])
            handoff_exact = all(torch.equal(x.cpu(), y.cpu()) for x,y in zip(s.kv, a.kv))
            assert handoff_exact
            logits = [s.logits.cpu()]
            for token in ref["continuation"][:-1]:
                s = self.model.decode(token, s, card=1)
                logits.append(s.logits.cpu())
            test = torch.stack(logits)
            cpu_first = self.model.prefill(ref["ids"], "hybrid", card=1).logits.cpu()
            cos = F.cosine_similarity(test, ref["logits"])
            cpu_cos = F.cosine_similarity(cpu_first, ref["logits"][0], dim=0)
            self.log("oracle", sample=i, n=len(ref["ids"]), copy_equal=handoff_exact,
                     predicted=test.argmax(-1).tolist(), reference=ref["continuation"], cos=cos.tolist(),
                     cpu_top1=int(cpu_first.argmax()), cpu_cos=float(cpu_cos))
            if cos.min() < 0.93 or cpu_cos < 0.93:
                raise RuntimeError("Unexpected divergence from reference")
        ids = self.prompt(256)
        ref = self.model.prefill(ids, "serial")
        for mode, slots in [("slp", 2), ("slp", 64), ("dslp", 32)]:
            test = self.model.prefill(ids, mode, slots)
            score = float(F.cosine_similarity(test.logits, ref.logits, dim=0))
            kv_cos = [float(F.cosine_similarity(x.flatten().float(), y.flatten().float(), dim=0))
                      for x,y in zip(test.kv,ref.kv)]
            match = torch.equal(test.logits, ref.logits)
            self.log("path", mode=mode, slots=slots, n=len(ids), exact_logits=match, cosine=score,
                     min_kv_cos=min(kv_cos), kv_cos=kv_cos, top1=int(test.logits.argmax()),
                     reference=int(ref.logits.argmax()))
            assert (match or mode == "dslp") and min(score, min(kv_cos)) > 0.97

    def measure(self, n, mode, repeat):
        ids = self.prompt(n)
        count = 2 if mode in ("dslp", "standard") else 1
        for i in range(count):
            torch.cuda.synchronize(i)
            torch.cuda.reset_peak_memory_stats(i)
        t = clock()
        state = self.model.prefill(ids, mode)
        token = int(state.logits.argmax())
        secs = clock() - t
        peak = [torch.cuda.max_memory_allocated(i) for i in range(count)]
        self.log("prefill", mode=mode, n=n, repeat=repeat, ttft_s=secs, tok_s=n/secs,
                 first=token, peak_bytes=peak, payload_bytes=state.payload)
        return state.logits.cpu()

    def sweep(self):
        modes = self.args.modes
        for j in modes:
            self.measure(1024, j, -1)
        for n in self.args.lengths:
            for r in range(self.args.repeats):
                out = {}
                for mode in modes[r % len(modes):] + modes[:r % len(modes)]:
                    out[mode] = self.measure(n, mode, r)
                if "standard" in out and "dslp" in out:
                    similarity = float(F.cosine_similarity(out["standard"], out["dslp"], dim=0))
                    self.log("ep_check", n=n, repeat=r, cosine=similarity,
                             top1_agree=bool(out["standard"].argmax() == out["dslp"].argmax()))
                    assert similarity > 0.97
                if "slp" in out:
                    scores = {mode:float(F.cosine_similarity(y, out["slp"], dim=0))
                              for mode,y in out.items()}
                    self.log("agreement", n=n, repeat=r, vs_slp=scores)
                    if "serial" in out:
                        assert torch.equal(out["serial"], out["slp"])
                    assert min(scores.values()) > 0.95

    @torch.inference_mode()
    def request(self, kind, start, idx, n, count):
        card = 0 if kind == "P" else 1
        dev = self.model.devices[card]
        ids = self.prompt(n) if kind == "P" else tokens(
            self.tok, ["The tallest mountain in the world is located in",
                       "The following Python function returns the sum of the first"][idx]
        )[:10]
        assert kind == "P" or len(ids) == 10
        with torch.cuda.device(dev), torch.cuda.stream(torch.cuda.Stream(device=dev)):
            start.wait()
            t0 = clock()
            state = self.model.prefill(ids, "slp" if kind == "P" else "hybrid", card=card)
            output = [int(state.logits.argmax())]
            first = clock()
            elapsed = []
            if kind == "D":
                last = first
                for _ in range(count-1):
                    state = self.model.decode(output[-1], state, card)
                    output.append(int(state.logits.argmax()))
                    now = clock()
                    elapsed.append(now-last)
                    last = now
            finish = clock()
            return dict(kind=kind, index=idx, start=t0, end=finish, first=first,
                        ttft_s=first-t0, duration_s=finish-t0, n=len(ids), output=output,
                        tpot_ms=1000*sum(elapsed)/len(elapsed) if elapsed else None,
                        intervals_ms=[1000*dt for dt in elapsed])

    def mixed(self):
        # Use separate host workers and GPU streams for decode microbatches.
        # One CPU executor dispatches all expert work to a shared OpenMP team.
        jobs = [("1P", 1, 0), ("1D", 0, 1), ("1P+1D", 1, 1),
                ("2D", 0, 2), ("1P+2D", 1, 2)]
        for r in range(-1, self.args.repeats):
            for name, ps, ds in (jobs[-1:] if r < 0 else jobs[r:]+jobs[:r]):
                gate = Barrier(ps+ds, timeout=45)
                n = 1024 if r < 0 else self.args.prefill
                count = 4 if r < 0 else self.args.decode
                fut = [self.pool.submit(self.request, k, gate, i, n, count)
                       for k, number in [("P", ps), ("D", ds)] for i in range(number)]
                records = [j.result() for j in fut]
                t = min(v["start"] for v in records)
                for v in records:
                    for key in ("start","end","first"):
                        v[key] -= t
                wall = max(v["end"] for v in records)
                overlap = min(v["end"] for v in records) - max(v["start"] for v in records)
                decs = [v for v in records if v["kind"]=="D"]
                self.log("concurrent", workload=name, repeat=r, wall_s=wall,
                         common_s=max(0, overlap), dec_tok_s=ds*(count-1)/(
                             max(v["end"] for v in decs) - min(v["first"] for v in decs)
                         ) if ds else None, requests=records)

    def transfer(self):
        # Same request really continues on D, separate from independent P+D workloads.
        for n in (256, self.args.prefill):
            original = self.model.prefill(self.prompt(n), "slp")
            token = int(original.logits.argmax())
            t = clock()
            clone = original.handoff(self.model.devices[1])
            torch.cuda.synchronize(1)
            dt = clock()-t
            a = self.model.decode(token, original, 0).logits.cpu()
            b = self.model.decode(token, clone, 1).logits.cpu()
            eq = torch.equal(a, b)
            self.log("transfer", n=n, seconds=dt, cache_bytes=sum(k.numel()*k.element_size()
                     for k in original.kv), logits_equal=eq, top1=[int(a.argmax()),int(b.argmax())],
                     cosine=float(F.cosine_similarity(a,b,dim=0)))
            assert F.cosine_similarity(a,b,dim=0) > 0.999

    def run(self):
        if self.args.check:
            self.compare()
        if self.args.lengths:
            self.sweep()
        if self.args.mixed:
            self.mixed()
        if self.args.transfer:
            self.transfer()
        if self.args.demo:
            from generate import generate
            prompt = "The capital of France is"
            for mode in ("slp", "dslp", "hybrid"):
                result = generate(self.model, tokens(self.tok, prompt), mode, 8)
                self.log("demo", prompt=prompt, text=self.tok.decode(result["ids"]), **result)
            from replay import Scheduler
            work = [(self.prompt(4096), 8), (tokens(self.tok, prompt), 12), (self.prompt(4099), 4)]
            records = Scheduler(self.model).replay(work)
            for record in records:
                self.log("replay", text=self.tok.decode(record["ids"]), **record)
        self.log("done")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="Fresh run name, written to results/<name>.jsonl")
    p.add_argument("--lengths", nargs="*", type=int, default=[])
    p.add_argument("--modes", nargs="+", default=["serial","slp","dslp"],
                   choices=["serial","slp","dslp","standard"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--check", action="store_true")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--fp8", action="store_true", help="Quantize only routed experts to E4M3FN")
    p.add_argument("--prefill", type=int, default=24576)
    p.add_argument("--decode", type=int, default=48, help="Output length including first token")
    args = p.parse_args()
    if args.decode < 2 or args.repeats < 1 or not (1 <= args.threads <= 64):
        p.error("Need decode>=2, repeats>=1 and 1..64 threads")
    if any(n < 4 or n % 4 for n in args.lengths):
        p.error("Use multiples of four for zigzag DSLP")
    Bench(args).run()


if __name__ == "__main__":
    cli()
