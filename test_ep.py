"""CPU-only unit test of real EP dispatch/combine code and causal stripes."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import torch
import engine
from pipeline import Exchange


class CPUExchange(Exchange):
    def swap(self, rank, x, kind):
        self.mail[rank] = x.clone()
        self.barrier.wait()
        result = self.mail[1-rank]
        self.barrier.wait()
        return result


class Experts:
    def __init__(self, bank, part):
        self.bank = bank
        self.part = part

    def acquire(self, layer, expert):
        return expert, self.bank[expert]

    def release(self, i):
        pass


def parallel(fn):
    cp = CPUExchange()
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(fn, rank, cp) for rank in (0,1)]
        return [future.result() for future in jobs]


def moe():
    torch.manual_seed(7)
    D, I, E, K = 32, 24, 8, 3
    with patch.multiple(engine, H=D, I=I, E=E, K=K):
        bank = torch.randn(E, 3*D*I, dtype=torch.bfloat16)*.05
        gate = torch.randn(E,D).float()*.1
        for n in [1,9,55]:
            for skew in (False, True):
                x = torch.randn(2*n,D,dtype=torch.bfloat16)
                w = {"mlp.gate":gate.clone()}
                if skew:
                    x[:,0]=1.
                    w["mlp.gate"][4:,0]=-20.
                direct = engine.gpu_moe(x,w,Experts(bank,range(E)),1,None,0)
                for op in [engine.standard_moe, engine.gpu_moe]:
                    def rank_fn(rank, cp):
                        ring = Experts(bank,range(rank*4,rank*4+4))
                        return op(x.chunk(2)[rank], w, ring, 1, cp, rank)
                    combined = torch.cat(parallel(rank_fn))
                    torch.testing.assert_close(combined, direct, atol=1e-4, rtol=.02)
    print("Both EP implementations agree with a single rank, including empty dispatch.")


def stripes():
    torch.manual_seed(7)
    n, d = 12, 2048
    def rand(a,b):
        return torch.randn(a,b,dtype=torch.bfloat16)*.01
    x = rand(n,d)
    w = {"input_layernorm":torch.ones(d,dtype=x.dtype),
         "self_attn.q_proj":rand(16*192,d),
         "self_attn.kv_a_proj_with_mqa":rand(576,d),
         "self_attn.kv_a_layernorm":torch.ones(512,dtype=x.dtype),
         "self_attn.kv_b_proj":rand(16*256,512),
         "self_attn.o_proj":rand(d,d)}
    idx = torch.arange(n)
    single, cache = engine.attention(x,w,engine.rope_table(idx),None,None,0)
    def rank_fn(rank,cp):
        stripes = idx.chunk(4)
        pos = torch.cat((stripes[rank],stripes[3-rank]))
        return engine.attention(x[pos],w,engine.rope_table(pos),None,cp,rank)
    out = parallel(rank_fn)
    parts = torch.cat([a for a,b in out]).chunk(4)
    full = torch.cat((parts[0],parts[2],parts[3],parts[1]))
    torch.testing.assert_close(full,single,atol=2e-3,rtol=.02)
    for _,kv in out:
        torch.testing.assert_close(kv,cache)
    print("Zigzag attention and compact KV agree with single-rank causal attention.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    moe()
    stripes()
