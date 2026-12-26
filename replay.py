"""FCFS offline request replay with one prefill worker and two decode slots.

Each input is a UTF-8 JSON line {"prompt": "...", "max_tokens": 12}.
All requests arrive at t=0. No HTTP service or network listener is started.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Lock
import argparse
from pathlib import Path
import time
import json

import torch

from settings import guard, tokenizer, tokens
from engine import Engine

clock = time.perf_counter


class Scheduler:
    def __init__(self, model, threshold=2048, cooldown=300.0, chunk=256):
        if len(model.devices) != 2:
            raise ValueError("Replay requires a P device and a D device")
        self.m, self.threshold, self.cooldown, self.chunk = model, threshold, cooldown, chunk
        self.last_decode = -float("inf")
        self.lock = Lock()

    def replay(self, requests):
        """A bounded queue backpressures P. Returns records in arrival order."""
        jobs = []
        self.t0 = clock()
        with ThreadPoolExecutor(max_workers=2) as decoders:
            for i, (ids, count) in enumerate(requests):
                if not ids or count < 1 or len(ids)+count > 163840:
                    raise ValueError(f"Invalid request {i}")
                # Admit at most two incomplete decodes and one prefill.
                pending = [j for j in jobs if not j.done()]
                with self.lock:
                    busy = bool(pending) or clock() - self.last_decode < self.cooldown
                mode = "hybrid" if len(ids) < self.threshold else ("slp" if busy else "dslp")
                begin = clock()
                data = dict(index=i, n=len(ids), mode=mode, begin_s=begin-self.t0)
                state, tail, first = None, ids, None
                if mode != "hybrid":
                    end = len(ids) if mode == "slp" else len(ids) // 4 * 4
                    state = self.m.prefill(ids[:end], mode)
                    tail = ids[end:]
                    if not tail:
                        first = int(state.logits.argmax())
                        data["ttft_s"] = clock()-self.t0
                    t = clock()
                    state = state.handoff(self.m.devices[1])
                    torch.cuda.current_stream(self.m.devices[1]).synchronize()
                    data["transfer_s"] = clock()-t
                if len(pending) >= 2:
                    # Do not queue an unbounded number of full KV caches.
                    wait(pending, return_when=FIRST_COMPLETED)
                jobs.append(decoders.submit(self._finish, data, state, tail, first, count))
        return [f.result() for f in jobs]

    @torch.inference_mode()
    def _finish(self, data, state, tail, first, count):
        dst = self.m.devices[1]
        with torch.cuda.device(dst), torch.cuda.stream(torch.cuda.Stream(device=dst)):
            if state is not None:
                for t in state.kv:
                    t.record_stream(torch.cuda.current_stream())
            data["d_start_s"] = clock()-self.t0
            for pos in range(0, len(tail), self.chunk):
                state = self.m.forward(tail[pos:pos+self.chunk], "hybrid", 1,
                                       past=state.kv if state else None)
            if first is None:
                first = int(state.logits.argmax())
                data["ttft_s"] = clock()-self.t0
            out = [first]
            while len(out)<count and out[-1] != 100001:
                state = self.m.decode(out[-1], state, 1)
                out.append(int(state.logits.argmax()))
            torch.cuda.current_stream().synchronize()
            data.update(ids=out, finish_s=clock()-self.t0)
        with self.lock:
            self.last_decode = clock()
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests",type=Path)
    parser.add_argument("--fp8",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    guard()
    tok = tokenizer()
    reqs = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines() if line.strip()]
    workload = [(tokens(tok,r["prompt"]), r.get("max_tokens",16)) for r in reqs]
    with args.out.open("x",encoding="utf-8") as f:
        m = Engine(fp8=args.fp8)
        for row in Scheduler(m).replay(workload):
            row.update(text=tok.decode(row["ids"]), physical=m.physical)
            print(json.dumps(row,ensure_ascii=False),file=f)


if __name__ == "__main__":
    main()
