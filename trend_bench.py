"""Paired scheduling controls for DeepSeek-V2-Lite. Launch with bash run.sh."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter as clock

import torch

from engine import Engine
from settings import guard, tokenizer, tokens, PASSAGE

PROMPTS = ["The tallest mountain in the world is located in",
           "The following Python function returns the sum of the first"]


class Experiment:
    def __init__(self, args):
        cards = guard()
        if len(cards) != 2:
            raise ValueError("Set CARDS=2,1")
        self.args = args
        self.file = (Path("results") / (args.out + ".jsonl")).open("x", encoding="utf-8")
        self.log("config", physical=cards,
                 affinity=sorted(os.sched_getaffinity(0)), model="deepseek-ai/DeepSeek-V2-Lite",
                 torch=torch.__version__, cuda=torch.version.cuda, args=vars(args))
        self.model = Engine(threads=args.threads, fp8=not args.bf16)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.d = 1
        self.ddev = self.model.devices[self.d]
        tok = tokenizer()
        self.prompts = [tokens(tok, text)[:10] for text in PROMPTS]
        self.base = tokens(tok, PASSAGE)[1:]
        assert all(len(ids)==10 for ids in self.prompts)
        self.streams = [torch.cuda.Stream(device=self.ddev) for _ in range(2)]
        self.pstreams = [torch.cuda.Stream(device=d) for d in self.model.devices]

    def log(self, kind, **kw):
        data = json.dumps(dict(kind=kind, **kw), ensure_ascii=False, allow_nan=False)
        print(data, file=self.file, flush=True)
        print(data[:220], flush=True)

    def prompt(self, n):
        return [100000] + (self.base * (n // len(self.base) + 1))[:n-1]

    @torch.inference_mode()
    def decoder(self, idx, gate, count):
        with torch.cuda.device(self.ddev), torch.cuda.stream(self.streams[idx]):
            gate.wait()
            begin = clock()
            state = self.model.prefill(self.prompts[idx], "hybrid", card=self.d)
            out = [int(state.logits.argmax())]
            times = [clock()]
            for _ in range(count-1):
                state = self.model.decode(out[-1], state, card=self.d)
                out.append(int(state.logits.argmax()))
                times.append(clock())
            return dict(start=begin, stamps=times, ids=out)

    @torch.inference_mode()
    def prefill(self, policy, gate, n):
        # The decode device never changes. Only the placement of P changes.
        card = self.d if policy == "shared" else 0
        mode = "dslp" if policy == "both" else "slp"
        ids = self.prompt(n)
        with torch.cuda.device(card), torch.cuda.stream(self.pstreams[card]):
            gate.wait()
            start = clock()
            s = self.model.prefill(ids, mode=mode, card=card)
            token = int(s.logits.argmax())
            return dict(start=start, end=clock(), token=token)

    def pd_case(self, policy, nd, r):
        n = self.args.prefill if r>=0 else 1024
        count = self.args.output if r>=0 else 5
        gate = Barrier(nd + int(policy!="alone"), timeout=60)
        jobs = [self.pool.submit(self.decoder,i,gate,count) for i in range(nd)]
        job = None if policy=="alone" else self.pool.submit(self.prefill,policy,gate,n)
        p = job.result() if job else None
        dec = [f.result() for f in jobs]
        t0 = min([q["start"] for q in dec]+([p["start"]] if p else []))
        if p:
            p["start"] -= t0
            p["end"] -= t0
        for d in dec:
            d["start"] -= t0
            d["stamps"] = [t-t0 for t in d["stamps"]]
        wall = max([d["stamps"][-1] for d in dec]+([p["end"]] if p else []))
        self.log("pd", repeat=r, policy=policy, nd=nd, wall_s=wall, p=p, dec=dec)

    def pd(self):
        policies = ["alone","shared","separate","both"]
        for policy in policies:
            self.pd_case(policy,2,-1)
        for r in range(self.args.rounds):
            for nd in ((1,2) if r%2==0 else (2,1)):
                shift=(r+nd-1)%len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    self.pd_case(policy,nd,r)

    def run(self):
        if "pd" in self.args.parts:
            self.pd()
        if "decode" in self.args.parts:
            from trend_decode import run_decode
            run_decode(self)
        self.pool.shutdown()
        self.log("done")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--steps",type=int,default=16)
    parser.add_argument("--output",type=int,default=40)
    parser.add_argument("--prefill",type=int,default=24576)
    parser.add_argument("--threads",type=int,default=24)
    parser.add_argument("--parts",nargs="+",choices=["pd","decode"],default=["pd","decode"])
    args=parser.parse_args()
    if args.prefill%4 or args.output<2 or min(args.rounds,args.steps,args.prefill)<1:
        parser.error("Positive sizes, multiple of four for prefill, output>=2")
    Experiment(args).run()
