"""A closed decode pool on a live vLLM worker. Only immutable prefix pages are shared."""

from copy import copy
import ctypes as ct
from pathlib import Path
import json
import os
from unittest.mock import patch
import sys
import time


# Content-addressed C++ source paths avoid rebuilding the same four extensions
# just because the experiment's frozen source directory has changed.
def cache_sources():
    import hashlib
    import shutil

    base = Path(__file__).resolve().parent
    if not (base / "river_vllm").exists():
        return base
    inputs = [base / "capture.cpp", *sorted(x for x in (base / "river_vllm").rglob("*") if x.is_file())]
    digest = hashlib.sha256()
    for f in inputs:
        digest.update(str(f.relative_to(base)).encode())
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    target = Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "frozen" / digest.hexdigest()
    for f in inputs:
        out = target / f.relative_to(base)
        if not out.exists():
            out.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(f, out)
        assert out.read_bytes() == f.read_bytes()
    sys.path.insert(0, str(target))
    return target


SOURCE = cache_sources()
import torch
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.utils import torch_utils
from river_vllm import queue_decode as qd
from river_vllm.conditional_decode import normalize_for_cosine
from contextlib import contextmanager
from functools import cache
from torch.utils.cpp_extension import load


@cache
def bridge():
    return load(
        "pool_capture_1219", sources=[str(SOURCE / "capture.cpp")], with_cuda=True, extra_cflags=["-O2"]
    )


@contextmanager
def conditional_capture(pool):
    c = bridge().Capture(pool)
    try:
        yield c
    finally:
        c.close()


from river_vllm.latched import cosine_scores, update_latched
from river_vllm.paged_gqa import decode_attention
from river_vllm.runtime import build_llm
from baseline import Control
import speed

OUT = Path(os.environ["RIVER_CASE_DIR"])
HERE = Path(__file__).resolve().parent
MAX_P = 1024
STEPS = 127


class Track(Control):
    full = True

    def forward(self, positions, ids, *args):
        self.inputs = get_forward_context(), positions, ids
        super().forward(positions, ids, *args)


def build():
    import vllm

    factory = vllm.LLM

    def create(**kwargs):
        kwargs["kv_cache_memory_bytes"] = int(float(os.getenv("POOL_KV", "5.5")) * 2**30)
        return factory(**kwargs)

    with patch.object(qd, "QueueDecode", Track), patch.object(vllm, "LLM", create):
        return build_llm(
            speed.archive.MODEL,
            tokenizer=speed.archive.TOKENIZER,
            threshold=0.70,
            capture_sizes=(128,),
            decode_graph="hetero",
            queue_policy="tiles",
            async_scheduling=False,
        )


def hook(worker):
    runner = worker.model_runner
    manager = runner.cudagraph_manager
    orig = manager.run_fullgraph

    def replay(desc):
        ctx, pos, ids = runner.river_decoder.inputs
        meta = next(iter(ctx.attn_metadata.values()))
        worker.snapshot = (pos.clone(), ids.clone(), meta.block_table.clone())
        return orig(desc)

    manager.run_fullgraph = replay


def init(worker, max_pool, steps):

    station = worker.pool_bench = Pool(worker, max_pool, steps)
    return station.first.tolist(), station.initial.tolist()


class Pool:
    def __init__(self, worker, p, steps):
        assert 128 <= p <= MAX_P and p % 128 == 0 and 1 <= steps <= STEPS
        self.pmax, self.steps = p, steps
        runner = worker.model_runner
        self.model = runner.get_model()
        self.dec = runner.river_decoder
        self.ctx = self.dec.inputs[0]
        self.body = self.dec.body
        pos, ids, tab = worker.snapshot
        assert len(ids) in (128, p) and int(pos.max()) + steps < 1024
        self.first = ids.long().repeat(p // len(ids))
        self.initial = pos.int().repeat(p // len(ids))
        self.table = torch.zeros((p, 64), device="cuda", dtype=torch.int32)
        # Reserve unique writable suffixes from unused blocks in this offline worker.
        # Full prompt blocks can be reused only by exact duplicates of this request.
        caches = [layer.self_attn.attn.kv_cache for layer in self.body.layers]
        if hasattr(worker, "packed_table"):
            self.table.copy_(worker.packed_table)
            self.caches = caches
        else:
            lens = pos.tolist()
            rows = tab.tolist()
            occupied = {0}
            for k, n in enumerate(lens):
                occupied.update(rows[k][: (n + 15) // 16])
            free = iter(sorted(set(range(len(caches[0]))) - occupied))
            tables = []
            src, dst = [], []
            for i in range(p):
                k = i % len(ids)
                n = lens[k]
                fixed = rows[k][: n // 16]
                writable = [next(free) for j in range((n % 16 + steps + 15) // 16)]
                if n % 16:
                    src.append(rows[k][n // 16])
                    dst.append(writable[0])
                pages = fixed + writable
                tables.append(pages + [0] * (64 - len(pages)))
            self.table.copy_(torch.tensor(tables, dtype=torch.int32, device="cuda"))
            src, dst = [torch.tensor(t, dtype=torch.long, device="cuda") for t in (src, dst)]
            for cache in caches:
                cache.index_copy_(0, dst, cache.index_select(0, src))
            self.caches = caches
            print("prefix", p, steps, len(occupied), len(caches[0]), "pages, first lengths", lens[:4])
        self.state_names = "ctrl head tail queue stamp gen depth chosen take table view len pos slots input tokens time x r last hidden res before initial launch kinds born".split()

        def new(*dims, dtype=torch.int32):
            return torch.zeros(dims, dtype=dtype, device="cuda")

        self.ctrl, self.head, self.tail, self.take = [new(32) for _ in range(4)]
        self.queue, self.stamp = [new(32 * p) for _ in range(2)]
        self.gen, self.depth = new(p), new(p * steps)
        self.chosen, self.view, self.len = new(512), new(512, 64), new(512)
        self.pos, self.slots, self.input = [new(512, dtype=torch.long) for _ in range(3)]
        self.tokens, self.time = new(p, steps + 1, dtype=torch.long), new(
            p * steps + 1, dtype=torch.long
        )
        self.x, self.r, self.last = [new(512, 2048, dtype=torch.bfloat16) for _ in range(3)]
        self.hidden, self.res, self.before = [new(p, 2048, dtype=torch.bfloat16) for _ in range(3)]
        self.launch, self.kinds = new(2 * p * steps, 33), new(p * steps)
        self.born = new(p)
        self.ptrs = torch.tensor(
            [getattr(self, f).data_ptr() for f in self.state_names], device="cuda", dtype=torch.long
        )
        self.lib = ct.CDLL(str(HERE / "pool.so"))
        self.run = self.lib.run
        self.run.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_uint64,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_float,
        ]
        self.run.restype = ct.c_int
        self.aux = torch.cuda.Stream()
        self.ref = self.head.new_empty((), dtype=torch.long)
        self.seen = self.head.new_empty((512,), dtype=torch.bool)
        self.all_low = self.seen.new_empty(())
        self.graphs = {}
        self.handles = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.a4 = self.dec.mixed
        self.normalized = self.body.norm

    def invoke(self, op, i, n=0, handle=0, x=None, y=None, z=None):
        rc = self.run(
            torch.cuda.current_stream().cuda_stream,
            self.ptrs.data_ptr(),
            op,
            i,
            n,
            handle,
            *(v.data_ptr() if v is not None else None for v in (x, y, z)),
            self.tau,
        )
        if rc:
            raise RuntimeError((rc, op, i, n))

    def context(self, n):
        ctx = copy(self.ctx)
        meta = copy(next(iter(ctx.attn_metadata.values())))
        meta.block_table = self.view[:n]
        meta.seq_lens = self.len[:n]
        meta.slot_mapping = self.slots[:n]
        meta.num_actual_tokens = n
        ctx.slot_mapping = {key: meta.slot_mapping for key in ctx.slot_mapping}
        ctx.attn_metadata = {key: meta for key in ctx.attn_metadata}
        return override_forward_context(ctx)

    def reset(self, p, b, h, l, deadline, policy, submit, audit=0):
        assert 0 <= policy < 40 and 0 < deadline
        assert p <= self.pmax and p % b == 0 and b in (64, 128, 256, 512) and 1 <= submit <= b
        assert 1 <= h <= b and 1 <= l <= b
        c = [0] * 32
        c[:7] = [p, b, self.steps, h, l, deadline, policy]
        c[6] = policy % 10
        c[27] = policy // 10
        c[20] = audit
        c[22] = submit
        self.ctrl.copy_(torch.tensor(c, dtype=torch.int32))
        for t in [
            self.head,
            self.tail,
            self.gen,
            self.depth,
            self.stamp,
            self.time,
            self.tokens,
            self.kinds,
        ]:
            t.zero_()
        if audit:
            self.launch.zero_()
        self.queue[:p].copy_(torch.arange(p, device="cuda", dtype=torch.int32))
        self.tail[0] = p
        self.tokens[:p, 0].copy_(self.first[:p])

    def sample(self, h, r, control):
        y = self.normalized(h, r)[0]
        logits = self.model.compute_logits(y)
        ids = logits.argmax(-1)
        self.invoke(4, int(control), x=ids, y=self.ref)

    def direct(self, mode, b, graph):
        self.invoke(0, -2)
        self.invoke(1, 0, b)
        pos = self.pos[:b]

        def advance(i, h, r, prev):
            h, r = self.body.layers[i](pos, h, r)
            if i == 15:
                self.ref.fill_(16)
                self.sample(h, r, True)
                return
            after, scores = cosine_scores(h, r, prev)
            update_latched(
                scores,
                self.slots[:b],
                self.seen[:b],
                self.tau,
                i + 1,
                self.ref,
                self.all_low,
                reset=i == 0,
            )
            handle = graph.new_handle()
            graph.set_handle(handle, self.all_low)

            def finish():
                x, res = h, r
                for layer in self.a4[i + 1 :]:
                    x, res = layer(pos, x, res, tail=True)
                self.sample(x, res, True)

            graph.capture_if_else(handle, finish, lambda: advance(i + 1, h, r, after))

        with self.context(b):
            x, r = self.body.embed_input_ids(self.input[:b]), None
            if mode == "full":
                self.ref.fill_(16)
                for op in self.body.layers:
                    x, r = op(pos, x, r)
                self.sample(x, r, True)
            else:
                advance(0, x, r, normalize_for_cosine(x, self.dec.epsilon))

    def stage(self, i, n):
        self.invoke(1, i, n)
        pos, x, r = self.pos[:n], self.x[:n], self.r[:n]
        with self.context(n):
            if i < 16:
                if i == 0:
                    x = self.body.embed_input_ids(self.input[:n])
                    prev = normalize_for_cosine(x, self.dec.epsilon)
                    r = None
                else:
                    prev = self.last[:n]
                y, res = self.body.layers[i](pos, x, r)
                norm, scores = cosine_scores(y, res, prev) if i < 15 else (None, None)
                self.invoke(2, i, n, x=y, y=res, z=norm)
                self.invoke(3, i, x=scores)
            elif i == 16:
                self.sample(x, r, False)
            else:
                y, res = self.a4[i - 16](pos, x, r, tail=True, out=x)
                if res.data_ptr() != r.data_ptr():
                    r.copy_(res)

    def capture(self, mode, b, tau):
        self.tau = torch.tensor(tau, dtype=torch.bfloat16).item()
        key = (mode, b, self.tau)
        if key in self.graphs:
            return self.graphs[key]
        g = torch.cuda.CUDAGraph()
        if mode == "pool":
            self.handles[key] = torch.empty(16, dtype=torch.int64, device="cuda")
        shapes = [b, 16, 32, 48 if b == 64 else 64, 64 if b == 64 else 96]
        if b >= 256:
            shapes = [b, 16, 64, 128, 192 if b == 256 else 256]
        stream = torch.cuda.current_stream()
        with patch.object(torch_utils, "current_stream", return_value=stream), decode_attention(
            self.body, 128
        ):
            # Warm all attention and matmul shapes on private suffix pages.
            self.reset(b, b, b, b, 1, 1, b)
            self.invoke(0, -2)
            self.invoke(1, 0, b)
            for n in set(shapes):
                with self.context(n):
                    x = self.body.embed_input_ids(self.input[:n])
                    h, r = self.body.layers[0](self.pos[:n], x, None)
                    self.a4[1](self.pos[:n], h, r, tail=True)
                    self.model.compute_logits(h).argmax(-1)
            stream.synchronize()
            g.capture_begin(pool=self.pool)
            try:
                with conditional_capture(self.pool) as graph:
                    if mode == "pool":
                        for i in [*range(16), 32, *range(17, 32), 16]:
                            if i == 32:
                                arms = [graph.new_handle() for _ in range(16)]
                                self.invoke(0, i, x=self.handles[key])
                                continue
                            if i < 16:
                                handle = graph.new_handle()
                                self.invoke(0, i, handle=handle)
                            else:
                                handle = arms[i - 17] if i > 16 else arms[-1]
                            graph.capture_switch(
                                handle, *[lambda n=n, i=i: self.stage(i, n) for n in shapes]
                            )
                    else:
                        self.direct(mode, b, graph)
            finally:
                g.capture_end()
        if mode == "pool":
            self.handles[key].copy_(torch.tensor(arms, dtype=torch.uint64).view(torch.int64))
        self.graphs[key] = g
        print(
            "captured", key, torch.cuda.memory_allocated() / 2**30, torch.cuda.mem_get_info()[0] / 2**30
        )
        return g

    def execute(self, mode, p, b, t, h, l, wait, policy, submit, audit):
        import numpy as np

        graph = self.capture(mode, b, t / 100)
        self.reset(p, b, h, l, wait, policy, submit, audit)
        torch.cuda.current_stream().synchronize()
        start = time.perf_counter()
        steps = p * self.steps // b
        for _ in range(steps):
            graph.replay()
        values = self.ctrl.tolist()
        while values[8] < p:
            assert mode == "pool" and values[7] < p * self.steps * 2 and values[8] >= 0, values
            todo = min(12, max(1, (p * self.steps - values[15]) // b))
            for _ in range(todo):
                graph.replay()
            values = self.ctrl.tolist()
        wall = time.perf_counter() - start
        assert (
            values[8] == p and values[15] == p * self.steps and self.gen[:p].min().item() == self.steps
        ), values
        assert (self.head == self.tail).all().item(), (self.head.tolist(), self.tail.tolist())
        st = self.time[: p * self.steps].cpu().numpy().reshape(p, self.steps)
        t0 = self.time[p * self.steps].item()
        tm = (st - t0) / 1e6
        depths = self.depth[: p * self.steps].cpu().numpy().reshape(p, self.steps)
        assert (
            depths.min() >= 1 and depths.max() <= 16 and (np.diff(tm, axis=1) > 0).all() and tm.min() > 0
        )
        diff = np.diff(tm, axis=1, prepend=np.zeros((p, 1)))
        tok = self.tokens[:p].tolist()
        rec = dict(
            mode=mode,
            p=p,
            b=b,
            t=t,
            h=h,
            l=l,
            wait=wait,
            policy=policy,
            submit=submit,
            wall=wall,
            ms=tm.max() / steps,
            rate=1000 * p * self.steps / tm.max(),
            mean=diff.mean(),
            p95=np.percentile(diff, 95),
            p99=np.percentile(diff, 99),
            worst=tm[:, -1].max() / self.steps,
            depth=depths.mean(),
            ticks=values[7],
            peak=values[16],
        )
        rec["req95"] = np.percentile(tm[:, -1] / self.steps, 95)
        rec["req50"] = np.percentile(tm[:, -1] / self.steps, 50)
        if audit:
            counts = self.launch[: values[7]].cpu().numpy()
            assert (
                int(counts[:, :16].sum()) == int(depths.sum())
                and int(counts[:, 17:32].sum()) == int((16 - depths).sum())
                and int(counts[:, 16].sum()) == p * self.steps
            ) or mode != "pool"
            rec.update(
                tokens=tok,
                depths=depths.tolist(),
                ms_by_id=tm.round(5).tolist(),
                waits=self.kinds[: p * self.steps].view(p, -1).tolist(),
                sizes=counts.tolist(),
            )
        print(
            "measured",
            mode,
            p,
            b,
            t,
            h,
            l,
            wait,
            policy,
            submit,
            "audit",
            audit,
            *(round(rec[k], 3) for k in ("ms", "mean", "p95", "depth", "rate", "wall", "ticks", "peak")),
            flush=True,
        )
        return rec, tok, depths


class PooledProjection(qd.Projection):
    """Use the production W4A4 packer and GEMM on homogeneous queue buckets."""

    def __call__(self, x, plan, tail, *, gated=False, out=None):
        if not tail:
            return super().__call__(x, plan, tail, gated=gated, out=out)
        b, k, n = len(x), self.k, self.n
        if (
            b not in (16, 32, 48, 64, 96, 128, 192, 256, 512)
            or x.shape != (b, k * (1 + int(gated)))
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported queue input")
        warps, code = qd.TUNING[k, n, 64 if b <= 64 else 128][0]
        if b % (16 * (code // 10)):
            code = 10 + code % 10
        lo = x.new_empty((b, k // 2))
        scale = x.new_empty((b, k // 32), dtype=torch.float32)
        y = x.new_empty((b, n)) if out is None else out
        if y.shape != (b, n) or not y.is_contiguous() or y.dtype != x.dtype:
            raise ValueError("Unexpected projection output")
        args = (x, self.high, self.low, self.scale, None, None, None, lo, scale, y)
        rc = self.lib.queue_tail(
            torch.cuda.current_stream().cuda_stream,
            *[None if v is None else v.data_ptr() for v in args],
            b,
            k,
            n,
            1,
            gated,
            warps,
            code,
        )
        if rc:
            raise RuntimeError(f"W4A4 GEMM failed with CUDA status {rc}")
        return y


def adapt():
    qd.Projection = PooledProjection


def measure(worker, specs, repeats):
    import numpy as np

    s = worker.pool_bench
    torch.cuda.empty_cache()
    stream = torch.cuda.current_stream()
    s.aux.wait_stream(stream)
    with torch.inference_mode(), torch.cuda.stream(s.aux):
        result = []
        for spec in specs:
            s.capture(spec[0], spec[2], spec[3] / 100)
        # Full closed-loop warmup per graph shape before trials.
        warmed = set()
        for spec in specs:
            key = spec[0], spec[2], spec[3]
            if key not in warmed:
                s.execute(*spec, 0)
                warmed.add(key)
        for i in range(repeats + 1):
            for j in list(range(len(specs)))[:: (1 if i % 2 == 0 else -1)]:
                spec = specs[j]
                data, tokens, dep = s.execute(*spec, int(i == repeats))
                if not i:
                    result.append((tokens, dep))
                else:
                    assert tokens == result[j][0] and np.array_equal(dep, result[j][1]), (i, j)
                (OUT / f"run-{j:02}-{i:02}.json").write_text(json.dumps(data))
    stream.wait_stream(s.aux)


if __name__ == "__main__":
    torch.set_num_threads(8)
    adapt()
    bridge()
    steps, rep = map(int, sys.argv[1:3])
    specs = json.loads(sys.argv[3])
    (OUT / "spec.json").write_text(json.dumps([steps, rep, specs]))
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    llm = build()
    data, digest = speed.schedule(128)
    llm.collective_rpc(hook)
    pre = speed.archive.generate(llm, data["timing"][0], 2)
    p = max(128, max(a[1] for a in specs))
    ((first, lens),) = llm.collective_rpc(init, args=(p, steps))
    assert first[:128] == [r["token_ids"][0] for r in pre["requests"]]
    assert lens[:128] == [len(r["input_ids"]) for r in data["timing"][0]]
    (OUT / "prefix.json").write_text(json.dumps(dict(first=first, lens=lens, digest=digest)))
    llm.collective_rpc(measure, args=(specs, rep))
