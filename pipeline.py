"""Bounded three-stream prefetch and two-rank CPU-staged collectives."""
from queue import Queue, Empty
from threading import Thread, Barrier, Event
import torch


class Ring:
    """A single list of expert slots is shared across all transformer layers.

    The ready and retired queues are the host-side ON/OFF signals. For a
    buffer, reuse is ordered on the device even if its consumer is still
    running. Never wait on an event until its record() has been submitted.
    """
    def __init__(self, weights, rank, world, slots, serial=False):
        self.serial = serial
        self.main = torch.cuda.current_stream()
        self.device = self.main.device
        self.load = torch.cuda.Stream()
        self.unload = torch.cuda.Stream()
        self.bank = weights
        self.layers = range(1, len(weights))
        self.part = range(rank * (64 // world), (rank + 1) * (64 // world))
        self.n = len(self.layers) * len(self.part)
        self.free, self.ready, self.retired = Queue(), Queue(), Queue()
        self.abort = Event()
        self.failure = None
        self.slots = torch.empty((1 if serial else slots, weights[1].size(1)),
                                 device=self.device, dtype=weights[1].dtype)
        self.load.wait_stream(self.main)
        for i in range(len(self.slots)):
            self.free.put((i, None))

    def pop(self, q):
        while not self.abort.is_set():
            try:
                return q.get(timeout=0.5)
            except Empty:
                continue
        raise RuntimeError("SLP aborted") from self.failure

    @torch.inference_mode()
    def worker(self, loading):
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(self.load if loading else self.unload):
                if loading:
                    for layer in self.layers:
                        for expert in self.part:
                            i, reusable = self.pop(self.free)
                            if reusable is not None:
                                self.load.wait_event(reusable)
                            self.slots[i].copy_(self.bank[layer][expert], non_blocking=True)
                            self.ready.put((layer, expert, i, self.load.record_event()))
                else:
                    for _ in range(self.n):
                        i, consumed = self.pop(self.retired)
                        self.unload.wait_event(consumed)
                        self.free.put((i, self.unload.record_event()))
        except BaseException as exc:
            if not self.abort.is_set():
                self.failure = exc
                self.abort.set()

    def __enter__(self):
        self.workers = []
        if not self.serial:
            for phase in [False, True]:
                t = Thread(target=self.worker, args=(phase,), daemon=True)
                self.workers.append(t)
                t.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            self.abort.set()
        for t in self.workers:
            t.join()
        self.main.wait_stream(self.load)
        self.main.wait_stream(self.unload)
        if not exc_type and self.failure:
            raise self.failure

    def acquire(self, layer, expert):
        if self.serial:
            self.slots[0].copy_(self.bank[layer][expert], non_blocking=True)
            return 0, self.slots[0]
        l, e, i, on = self.pop(self.ready)
        assert (layer, expert) == (l, e)
        self.main.wait_event(on)
        return i, self.slots[i]

    def release(self, i):
        if not self.serial:
            self.retired.put((i, self.main.record_event()))


class Exchange:
    """Two-way simultaneous send/receive. Host staging works without CUDA P2P.

    A D2H sync precedes publication. The destination CUDA allocator tracks
    the pinned source until H2D is finished. Both peers must hold references
    before either can overwrite the mailbox.
    """
    def __init__(self):
        self.barrier = Barrier(2, timeout=60)
        self.mail = [None, None]
        self.payload = [{}, {}]

    def swap(self, rank, x, kind):
        x = x.contiguous()
        host = torch.empty_like(x, device='cpu', pin_memory=True)
        host.copy_(x, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        self.mail[rank] = host
        counts = self.payload[rank]
        counts[kind] = counts.get(kind, 0) + x.numel() * x.element_size()
        self.barrier.wait()
        other = self.mail[1-rank]
        self.barrier.wait()
        return other.to(device=x.device, non_blocking=True)

    def gather(self, rank, x, kind):
        y = self.swap(rank, x, kind)
        return torch.cat((y, x) if rank else (x, y))

    def reduce_scatter(self, rank, partial):
        # The two ranks exchange the remote halves of their weighted sums.
        chunks = partial.chunk(2)
        remote = self.swap(rank, chunks[1-rank], 'combine')
        return chunks[rank] + remote
