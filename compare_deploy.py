"""Matched two-card replay, counting the entire request lifetime including KV transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import Barrier
from time import perf_counter as clock

import torch
import torch.nn.functional as F

from settings import guard, tokenizer, tokens, PASSAGE
from trend_bench import PROMPTS


def workloads(n):
    tok = tokenizer()
    base = tokens(tok, PASSAGE)[1:]
    seqs = [[100000] + (base * (1+n // len(base)))[:n-1]]
    seqs.extend(tokens(tok, p)[:10] for p in PROMPTS)
    assert [len(s) for s in seqs] == [n, 10, 10]
    return seqs


def check_devices():
    phys = guard()
    if len(phys) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("Exactly two guarded cards required")
    for i, uid in enumerate(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
        if str(torch.cuda.get_device_properties(i).uuid) != uid[4:]:
            raise RuntimeError("Device order mismatch")
    return phys


class Writer:
    def __init__(self, args):
        self.f = Path("results", args.out + ".jsonl").open("x", encoding="utf8")
        self.log("config", args=vars(args), physical=check_devices(),
                 affinity=sorted(os.sched_getaffinity(0)), torch=torch.__version__,
                 cuda=torch.version.cuda, gpu=[torch.cuda.get_device_name(i) for i in range(2)])

    def log(self, kind, **row):
        s = json.dumps(dict(kind=kind, **row), allow_nan=False)
        print(s, file=self.f, flush=True)
        print(s[:200], flush=True)


def sample(state, result):
    result["ids"].append(int(state.logits.argmax()))
    result["stamps"].append(clock())


def empty_trace():
    return dict(ids=[], stamps=[], transfer_s=0., kv_bytes=0)


def finish(traces, t0):
    for result in traces:
        result["stamps"] = [t - t0 for t in result["stamps"]]
    return max(tr["stamps"][-1] for tr in traces)


def compare_logits(ref, pred):
    return dict(cosine=F.cosine_similarity(ref, pred, dim=-1).item(),
                ref=int(ref.argmax()), pred=int(pred.argmax()))


class Test:
    def __init__(self, args):
        self.args = args
        self.out = Writer(args)
        self.dev = [torch.device("cuda", i) for i in range(2)]
        self.prompts = workloads(args.prefill)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.streams = [[torch.cuda.Stream(device=d) for d in self.dev] for _ in self.prompts]
        self.hybrid = args.engine == "hybrid"
        if self.hybrid:
            from engine import Engine
            from hybrid_tp import HybridTP
            self.m = Engine(threads=args.threads, fp8=True)
            self.tp = HybridTP(self.m)
        else:
            from tp_model import TPModel
            self.models = [TPModel(0, d, world=1) for d in self.dev]
        self.policies = ["replicas", "pd"] + (["tp2"] if self.hybrid else [])

    def prefill(self, i, card, tp=False):
        ids = self.prompts[i]
        if self.hybrid:
            mode = "hybrid" if i else "slp"
            if tp:
                return self.tp.run(ids, mode)
            return self.m.prefill(ids, mode, card=card)
        return self.models[card].prefill(ids)

    def decode(self, x, state, card, tp=False):
        if self.hybrid:
            if tp:
                return self.tp.decode(x, state)
            return self.m.decode(x, state, card)
        return self.models[card].decode(x, state)

    @torch.inference_mode()
    def reference(self):
        # Generate a fixed trace per precision before all timed runs.
        self.ref = []
        checks = []
        for i, prompt in enumerate(self.prompts):
            state = self.prefill(i, 0)
            ids = [int(state.logits.argmax())]
            p = state.logits.cpu()
            d = None
            size = self.args.short if i else self.args.long
            for j in range(1, size):
                state = self.decode(ids[-1], state, 0)
                ids.append(int(state.logits.argmax()))
                if j == 1:
                    d = state.logits.cpu()
            self.ref.append(ids)
            checks.append([p, d])
            del state
        self.out.log("reference", ids=self.ref)
        if not self.hybrid:
            torch.save(dict(ids=self.ref, checks=checks, prefill=self.args.prefill),
                       Path("results", self.args.out + "_check.pt"))
        for tp in ([False, True] if self.hybrid else [False]):
            for i, (p, d) in enumerate(checks):
                state = self.prefill(i, 1, tp)
                match = [compare_logits(p, state.logits.cpu())]
                if d is not None:
                    state = self.decode(self.ref[i][0], state, 1, tp)
                    match.append(compare_logits(d, state.logits.cpu()))
                self.out.log("check", policy="tp2" if tp else "replica2", request=i, scores=match)
                del state

    @torch.inference_mode()
    def task(self, indices, policy, a, gate, lengths):
        # Longest prompt placed first. The two short prompts together are
        # smaller than the long one, hence they share the other replica.
        long = indices[0] == 0
        card = a if long else 1-a
        tp = policy == "tp2"
        results = [empty_trace() for _ in indices]
        with ExitStack() as stack:
            for stream in self.streams[indices[0]]:
                stack.enter_context(torch.cuda.stream(stream))
            gate.wait()
            states = []
            for k, i in enumerate(indices):
                states.append(self.prefill(i, card, tp))
                sample(states[-1], results[k])
            if policy == "pd" and long and lengths[0] > 1:
                card = 1-a
                start = clock()
                states[0] = states[0].handoff(self.dev[card])
                torch.cuda.current_stream(self.dev[card]).synchronize()
                results[0]["transfer_s"] = clock() - start
                results[0]["kv_bytes"] = sum(t.nbytes for t in states[0].kv)
            for j in range(1, lengths[indices[0]]):
                xs = [self.ref[i][j-1] for i in indices]
                if len(indices) == 1:
                    states = [self.decode(xs[0], states[0], card, tp)]
                else:
                    states = self.models[card].decode_many(xs, states)
                for state, result in zip(states, results):
                    sample(state, result)
        return results

    def case(self, policy, nd, r, a, n):
        lengths = [n] + [self.args.short]*nd
        groups = [[i] for i in range(1+nd)] if self.hybrid else [[0], list(range(1, nd+1))]
        for dev in self.dev:
            torch.cuda.synchronize(dev)
        starts = []
        gate = Barrier(len(groups), action=lambda: starts.append(clock()), timeout=60)
        futures = [self.pool.submit(self.task, g, policy, a, gate, lengths) for g in groups]
        traces = [tr for f in futures for tr in f.result()]
        wall = finish(traces, starts[0])
        assert list(map(lambda x: len(x["ids"]), traces)) == lengths
        self.out.log("case", policy=policy, nd=nd, repeat=r, long=n, a=a if policy!="tp2" else 0,
                     wall_s=wall, traces=traces)

    def run(self):
        self.reference()
        for policy in self.policies:
            for nd in (1, 2):
                self.case(policy, nd, -1, nd-1, self.args.long)
        for r in range(self.args.rounds):
            for nd in ((1, 2) if r%2 == 0 else (2, 1)):
                # Counterbalance physical placement and order independently.
                a = (r+nd-1) % 2
                shift = (r+nd-1) % len(self.policies) if self.hybrid else ((r//2+nd-1) % 2)
                for policy in self.policies[shift:] + self.policies[:shift]:
                    self.case(policy, nd, r, a, self.args.long)
        self.pool.shutdown()
        self.out.log("done")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine", required=True, choices=["hybrid","resident","nccl"])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--prefill", type=int, default=24576)
    parser.add_argument("--long", type=int, default=8)
    parser.add_argument("--short", type=int, default=40)
    parser.add_argument("--reference")
    parser.add_argument("--chunk", type=int, default=4096)
    args = parser.parse_args()
    if min(args.rounds, args.threads, args.prefill, args.long, args.chunk) <= 0 or args.short < 2:
        parser.error("Invalid size")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.engine == "nccl":
        from compare_nccl import run
        run(args)
    else:
        Test(args).run()
