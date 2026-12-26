"""Hold prompts, initial KV and teacher tokens fixed across decode schedules."""
from threading import Barrier
from time import perf_counter as clock

import torch
import torch.nn.functional as F
from batch_decode import batch_decode


@torch.inference_mode()
def reference(exp, start, steps):
    inputs, scores = [], []
    for initial in start:
        row = []
        state = initial
        for _ in range(steps):
            row.append(int(state.logits.argmax()))
            state = exp.model.decode(row[-1],state,exp.d)
            scores.append(state.logits)
        inputs.append(row)
    return inputs, torch.stack(scores).view(2, steps, -1)


@torch.inference_mode()
def paired(exp, states, tokens, mode):
    # All token steps end with a host-visible greedy prediction. Input tokens
    # come from the unbatched reference so argmax ties cannot change the workload.
    states = states.copy()
    result = [[],[]]
    logits = [[],[]]
    arrivals = [[],[]]

    @torch.inference_mode()
    def worker(i, gate):
        with torch.cuda.device(exp.ddev),torch.cuda.stream(exp.streams[i]):
            gate.wait()
            for token in tokens[i]:
                states[i] = exp.model.decode(token, states[i], exp.d)
                logits[i].append(states[i].logits)
                result[i].append(int(states[i].logits.argmax()))
                arrivals[i].append(clock())

    torch.cuda.synchronize(exp.ddev)
    if mode == "dual":
        gate = Barrier(3,timeout=30)
        jobs = [exp.pool.submit(worker,i,gate) for i in range(2)]
        t0 = clock()
        gate.wait()
        for f in jobs:
            f.result()
    else:
        with torch.cuda.device(exp.ddev), torch.cuda.stream(exp.streams[0]):
            t0 = clock()
            for j, pair in enumerate(zip(*tokens)):
                if mode == "batch":
                    states = batch_decode(exp.model, pair, states, exp.d)
                    ids = torch.stack([s.logits for s in states]).argmax(-1).tolist()
                    now = clock()
                    for i in range(2):
                        logits[i].append(states[i].logits)
                        result[i].append(ids[i])
                        arrivals[i].append(now)
                else:
                    assert mode in ("sequential","single")
                    for i in range(1 if mode=="single" else 2):
                        states[i] = exp.model.decode(pair[i],states[i],exp.d)
                        logits[i].append(states[i].logits)
                        result[i].append(int(states[i].logits.argmax()))
                        arrivals[i].append(clock())
    if mode=="single":
        arrivals, logits, result = arrivals[:1],logits[:1],result[:1]
    wall = max(ts[-1] for ts in arrivals)-t0
    torch.cuda.synchronize(exp.ddev)
    return wall, torch.stack([torch.stack(v) for v in logits]), result, [
        [t-t0 for t in ts] for ts in arrivals]


def run_decode(exp):
    dev = exp.ddev
    modes = ["single","sequential","batch","dual"]
    for n in (10,4096):
        states = []
        for p in exp.prompts:
            if n==10:
                s = exp.model.prefill(p, "hybrid", card=exp.d)
            else:
                ids = (p+(exp.base*(n//len(exp.base)+1)))[:n]
                s = exp.model.prefill(ids,"slp").handoff(dev)
            states.append(s)
        torch.cuda.synchronize(dev)
        token_rows, ref = reference(exp, states, exp.args.steps)
        exp.log("reference",n=n,inputs=token_rows,expected=ref.argmax(-1).tolist())
        for r in range(-1,exp.args.rounds):
            shift = max(0,r)%len(modes)
            for mode in modes[shift:]+modes[:shift]:
                inputs = token_rows if r>=0 else [row[:3] for row in token_rows]
                seconds, logits, ids, arrivals = paired(exp, states, inputs, mode)
                count, steps = logits.shape[:2]
                expected = ref[:count,:steps]
                cos = float(F.cosine_similarity(logits, expected, dim=-1).min())
                matches = int((logits.argmax(-1)==expected.argmax(-1)).sum())
                exp.log("decode", repeat=r,n=n,mode=mode,wall_s=seconds,
                        throughput=count*steps/seconds, min_cos=cos,matched=matches,
                        scored=count*steps,ids=ids,arrivals=arrivals)
                if cos<.97 or (mode!="batch" and matches!=count*steps):
                    raise RuntimeError(f"Decode consistency check failed: {mode} {cos} {matches}")
