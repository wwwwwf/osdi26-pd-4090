"""Run two NCCL ranks with mixed prefill/decode and batched short continuations."""
from datetime import timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as clock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from compare_deploy import (Writer, check_devices, compare_logits, empty_trace,
                            finish, sample, workloads)
from tp_model import TPModel


def run(args):
    if args.reference is None:
        raise ValueError("Run the resident reference first")
    check_devices()
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    with TemporaryDirectory() as tmp:
        init = Path(tmp, "store").as_uri()
        mp.spawn(worker, args=(args, init), nprocs=2, join=True)


def worker(rank, args, init):
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    physical = check_devices()
    print("NCCL rank", rank, "physical", physical[rank], flush=True)
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=2,
                            timeout=timedelta(minutes=4), device_id=torch.device("cuda", rank))
    try:
        run_rank(rank, args)
    finally:
        dist.destroy_process_group()


def run_rank(rank, args):
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    seqs = workloads(args.prefill)
    ids = ref["ids"]
    assert ref["prefill"] == args.prefill and [len(s) for s in ids] == [args.long, args.short, args.short]
    log = Writer(args).log if rank == 0 else lambda *a, **kw: None
    log("reference", ids=ids, nccl=torch.cuda.nccl.version(), peer=torch.cuda.can_device_access_peer(0, 1))
    m = TPModel(rank, torch.device("cuda", rank))
    for i, (p, d) in enumerate(ref["checks"]):
        state = m.prefill(seqs[i])
        scores = [compare_logits(p, state.logits.cpu())]
        if d is not None:
            state = m.decode(ids[i][0], state)
            scores.append(compare_logits(d, state.logits.cpu()))
        log("check", policy="tp2", request=i, scores=scores)
        del state

    def case(nd, r, chunk):
        policy = "tp2" if chunk == args.prefill else "tp2_chunk"
        traces = [empty_trace() for _ in range(1+nd)]
        torch.cuda.synchronize(rank)
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize(rank)
        t0 = clock()
        shorts = []
        for i in range(1, nd+1):
            shorts.append(m.prefill(seqs[i]))
            sample(shorts[-1], traces[i])
        j = 1
        long = None

        def advance(p):
            nonlocal j, long, shorts
            if j < args.short:
                xs = [ids[i][j-1] for i in range(1, nd+1)]
                if p:
                    long, shorts = m.mixed(p, xs, shorts, past=long)
                else:
                    shorts = m.decode_many(xs, shorts)
                for k, st in enumerate(shorts):
                    sample(st, traces[k+1])
                j += 1
            else:
                long = m.prefill(p, past=long)

        for start in range(0, args.prefill, chunk):
            advance(seqs[0][start:start+chunk])
        sample(long, traces[0])
        for k in range(1, args.long):
            advance([ids[0][k-1]])
            sample(long, traces[0])
        while j < args.short:
            advance([])
        wall = finish(traces, t0)
        # Every rank observes each token. Exchange only after the last timestamp.
        times = [None, None]
        dist.all_gather_object(times, (wall, [x["ids"] for x in traces]))
        assert times[0][1] == times[1][1]
        log("case", policy=policy, nd=nd, repeat=r, long=args.long, a=0,
            wall_s=max(x[0] for x in times), traces=traces,
            rank_wall_s=[x[0] for x in times], chunk=chunk)

    chunks = list(dict.fromkeys((args.prefill, min(args.chunk, args.prefill))))
    for r in range(-1, args.rounds):
        for nd in ((1, 2) if r%2 == 0 else (2, 1)):
            for chunk in (chunks if (r+nd)%2 else chunks[::-1]):
                case(nd, r, chunk)
    log("done")
