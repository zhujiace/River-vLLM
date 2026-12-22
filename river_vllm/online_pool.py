"""Opt-in, single-worker River decode graphs over caller-reserved KV pages.

The caller owns the pages for the entire lifetime of the pool. Never use a
table whose writable pages can be reassigned by the native vLLM scheduler.
"""

from copy import copy
import ctypes as ct
from functools import cache
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load
from vllm.forward_context import override_forward_context
from vllm.utils import torch_utils

from .conditional_decode import normalize_for_cosine
from .greedy import greedy_ids
from .ifelse_bridge import conditional_capture
from .latched import cosine_scores
from .online import (
    THREE_DEPTHS, LiveDecode, discrete_depths, drain_depth, shared_prefix_tokens,
    three_thresholds, validate_pages,
)
from .online_gates import gate_store, update_latched
from .paged_gqa import decode_attention
from .queue_decode import QueueDecode


@cache
def _operations():
    path = load(
        "river_online_ops",
        sources=[str(Path(__file__).with_name("online_ops.cu"))],
        is_python_module=False,
        extra_cuda_cflags=["-O3", "-std=c++17"],
    )
    return ct.CDLL(path)


class DecodePool:
    """Dedicated SM86 BF16 → W4A4 worker, prefilled prompts, greedy decode.

    Construct on the worker from its captured single-token forward context,
    one next position and first generated ID per prepared prompt, and a
    [slots,64] table of 16-token KV pages. A slot may be reused for the same
    prompt when its owner finishes. All calls are on the same worker stream.
    """

    def __init__(self, worker, context, positions, first_tokens, table, steps):
        runner = worker.model_runner
        self.model = runner.get_model()
        self.dec = runner.river_decoder
        self.ctx = context
        self.body = self.dec.body
        p = len(positions)
        if not isinstance(self.dec, QueueDecode) or len(self.body.layers) != 16:
            raise ValueError("Expected a River 1B queue decoder with 16 layers")
        if p < 128 or p > 8192 or p % 128 or not 1 <= steps <= 127:
            raise ValueError("Prepare 128..8192 slots in groups of 128, and 1..127 decode steps")
        if positions.shape != (p,) or first_tokens.shape != (p,) or table.shape != (p, 64):
            raise ValueError("Mismatched prompt lengths, first tokens, or page table")
        device = torch.device("cuda", torch.cuda.current_device())
        if any(
            t.device != device or t.dtype not in (torch.int32, torch.int64)
            for t in (positions, first_tokens, table)
        ):
            raise ValueError("Expected integer prompt state on the worker GPU")
        if not bool(((first_tokens >= 0) & (first_tokens < 128256)).all()):
            raise ValueError("Invalid first generated token")
        caches = [layer.self_attn.attn.kv_cache for layer in self.body.layers]
        lengths, blocks = positions.tolist(), table.tolist()
        validate_pages(lengths, blocks, steps, min(len(kv) for kv in caches))
        # Slots keep the same prompt for this pool's entire lifetime. Discover
        # physical sharing once, outside CUDA graph capture and replay.
        shared = shared_prefix_tokens(lengths, blocks)
        self.pmax, self.steps = p, steps
        self.first = first_tokens.long().contiguous().clone()
        self.initial = positions.int().contiguous().clone()
        self.table = table.int().contiguous().clone()
        # Amortize the second kernel and FP32 scratch traffic on long prefixes.
        # Both buffers must outlive all captured graphs on this worker.
        self.prefix = self.prefix_scratch = None
        if shared >= 512:
            self.prefix = self.table[0, :shared // 16]
            self.prefix_scratch = torch.empty((512 * 8, 264), dtype=torch.float32, device=device)
        self.state_names = "ctrl head tail queue stamp gen depth chosen take table view len pos slots input tokens time x r hidden res initial launch kinds born".split()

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
        self.x, self.r = [new(512, 2048, dtype=torch.bfloat16) for _ in range(2)]
        self.hidden, self.res, self.before = [new(p, 2048, dtype=torch.bfloat16) for _ in range(3)]
        self.launch, self.kinds = new(1 + 5 * 512), new(p)
        self.born = new(p)
        self.arrival, self.admitted = [new(p, dtype=torch.long) for _ in range(2)]
        self.budget, self.trace = new(p), new(p, steps)
        self.threshold = new(1, dtype=torch.float32)
        self.middle_threshold = new(1, dtype=torch.float32)
        self.scores = new(512, dtype=torch.bfloat16)
        self.state_names += ["arrival", "admitted", "budget", "trace", "threshold"]
        self.ptrs = torch.tensor(
            [getattr(self, f).data_ptr() for f in self.state_names], device="cuda", dtype=torch.long
        )
        self.lib = _operations()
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

    def session(self, **settings):
        """Open one streaming session. See LiveDecode for supported policies."""
        return LiveDecode(self, **settings)

    def invoke(self, op, i, n=0, handle=0, x=None, y=None):
        rc = self.run(
            torch.cuda.current_stream().cuda_stream,
            self.ptrs.data_ptr(),
            op,
            i,
            n,
            handle,
            *(v.data_ptr() if v is not None else None for v in (x, y)),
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
        if getattr(self, "_live_owner", None) is not None:
            raise RuntimeError("Cannot reset a live queue")
        assert 0 <= policy <= 28 and 0 < deadline
        assert p <= self.pmax and p % b == 0 and b in (16, 32, 64, 128, 256, 512) and 1 <= submit <= b
        assert 1 <= h <= b and 1 <= l <= b
        c = [0] * 32
        c[:7] = [p, b, self.steps, h, l, deadline, policy]
        if policy in (26, 27, 28):
            if h != b or submit != b:
                raise ValueError("Aligned dispatch requires full-width input and trunk queues")
            c[6] = 15
        if policy == 16:
            c[6] = 11
            c[19] = 1
        if audit:
            raise ValueError("Separate per-layer launch tracing is unsupported in a live session")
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
        self.queue[:p].copy_(torch.arange(p, device="cuda", dtype=torch.int32))
        self.tail[0] = p
        self.tokens[:p, 0].copy_(self.first[:p])

    def sample(self, h, r, control):
        y = self.normalized(h, r)[0]
        ids = greedy_ids(self.model, y)
        self.invoke(4, int(control), x=ids, y=self.ref)

    def direct(self, mode, b, graph):
        self.invoke(1, 0, b)
        pos = self.pos[:b]

        def advance(i, h, r, prev):
            h, r = self.body.layers[i](pos, h, r)
            if i == 15:
                self.ref.fill_(16)
                assert r.data_ptr() == initial.data_ptr()
                self.x[:b].copy_(h)
                return
            after, scores = cosine_scores(h, r, prev)
            update_latched(
                scores,
                self.slots[:b],
                self.seen[:b],
                self.threshold,
                i + 1,
                self.ref,
                self.all_low,
                reset=i == 0,
            )
            handle = graph.new_handle()
            graph.set_handle(handle, self.all_low)

            def finish():
                x, res = h, r
                for j in range(i + 1, 16):
                    x, res = self.a4[j](pos, x, res, tail=True, out=self.x[:b] if j == 15 else None)
                assert res.data_ptr() == initial.data_ptr()

            graph.capture_if_else(handle, finish, lambda: advance(i + 1, h, r, after))

        with self.context(b):
            x, r = self.body.embed_input_ids(self.input[:b]), None
            if mode == "full":
                self.ref.fill_(16)
                for op in self.body.layers:
                    x, r = op(pos, x, r)
                self.sample(x, r, True)
            else:
                # All exit branches share the same residual and destination.
                # Keep just one vocabulary projection for the whole graph branch.
                initial = x
                advance(0, x, r, normalize_for_cosine(x, self.dec.epsilon))
                self.sample(self.x[:b], initial, True)

    def stage(self, i, n, *, forward=False, retained=False):
        if not retained:
            self.invoke(1, i, n)
        pos, x, r = self.pos[:n], self.x[:n], self.r[:n]
        with self.context(n):
            if i < 16:
                if i == 0:
                    x = self.body.embed_input_ids(self.input[:n])
                    prev = normalize_for_cosine(x, self.dec.epsilon)
                    r = None
                else:
                    prev = None
                y, res = self.body.layers[i](pos, x, r)
                if i < 15:
                    gate_store(self, y, res, prev, forward=forward)
                else:
                    self.invoke(2, i, n, x=y, y=res)
                    self.invoke(3, i)
            elif i == 16:
                self.sample(x, r, False)
            else:
                y, res = self.a4[i - 16](pos, x, r, tail=True, out=x)
                if res.data_ptr() != r.data_ptr():
                    r.copy_(res)

    def discrete(self, graph, shapes, exits, key):
        """Score once and dispatch packed groups to contiguous continuations."""
        three = key[0] == "three"
        depths = exits if three else exits[:2]
        early = depths[0]
        b = shapes[0]
        root = graph.new_handle()
        repeat = graph.new_handle()
        self.handles[key] = torch.empty(1, dtype=torch.int64, device="cuda")
        self.invoke(11, len(depths), handle=root, x=self.handles[key])

        def prefix():
            self.invoke(1, 0, b)
            pos = self.pos[:b]
            with self.context(b):
                h, r = self.body.embed_input_ids(self.input[:b]), None
                for i in range(early - 1):
                    h, r = self.body.layers[i](pos, h, r)
                previous = normalize_for_cosine(h + r, self.dec.epsilon)
                h, r = self.body.layers[early - 1](pos, h, r)
                _, scores = cosine_scores(h, r, previous)
                self.invoke(2, 0, b, x=h, y=r)
                self.invoke(12, 0, x=scores, y=self.middle_threshold if three else None)
            self.invoke(10, 0, handle=repeat)

        def finish(queue, n, depth):
            self.invoke(1, queue, n)
            pos = self.pos[:n]
            with self.context(n):
                if queue:
                    h, r = self.x[:n], self.r[:n]
                else:
                    h, r = self.body.embed_input_ids(self.input[:n]), None
                for i in range(early if queue else 0, depth):
                    h, r = self.body.layers[i](pos, h, r)
                for i in range(depth, 16):
                    h, r = self.a4[i](pos, h, r, tail=True, out=self.x[:n])
                self.ref.fill_(depth)
                self.sample(h, r, queue + 1)

        def direct(n):
            if n:
                depth = (early if n <= 32 else depths[-1]) if three else drain_depth(exits, n)
                finish(0, n, depth)

        graph.capture_switch(
            root, lambda: graph.capture_while(repeat, prefix),
            *[lambda q=q, d=d: finish(q, b, d) for q, d in enumerate(depths, 1)],
            *[lambda n=n: direct(n) for n in shapes],
        )

        return [repeat]

    def capture(self, mode, b, tau, exits=None):
        if getattr(self, "_live_owner", None) is not None:
            raise RuntimeError("Cannot recapture or change the threshold of a live queue")
        if mode == "three":
            gates = three_thresholds(tau, exits)
            tau, middle = torch.tensor(gates, dtype=torch.bfloat16).tolist()
            if tau == middle:
                raise ValueError("The two thresholds coincide after BF16 rounding")
            self.middle_threshold.fill_(middle)
        self.threshold.fill_(torch.tensor(tau, dtype=torch.bfloat16).item())
        loop = mode == "burst"
        retain = mode == "retained" or loop
        separate = mode == "aligned" or retain
        queued = mode == "pool" or separate
        packed = mode in ("discrete", "three")
        key = (mode, b, discrete_depths(exits)) if mode == "discrete" else (mode, b)
        if mode == "three":
            key = (mode, b, THREE_DEPTHS)
        if key in self.graphs:
            return self.graphs[key]
        g = torch.cuda.CUDAGraph()
        if queued:
            self.handles[key] = torch.empty(16 + int(separate) + int(loop), dtype=torch.int64, device="cuda")
        shapes = [b, 16, 32, 48 if b == 64 else 64, 64 if b == 64 else 96]
        if b < 64:
            # Index zero is a full group, then 1..2 cover partial groups.
            # The bridge has five arms, pad unused ones with empty captures.
            shapes = [b, 16, 32 if b == 32 else 0, 0, 0]
        if b >= 256:
            shapes = [b, 16, 64, 128, 192 if b == 256 else 256]
        stream = torch.cuda.current_stream()
        with (
            patch.object(torch_utils, "current_stream", return_value=stream),
            decode_attention(self.body, max(128, b), prefix=self.prefix, scratch=self.prefix_scratch),
        ):
            # Warm all attention and matmul shapes on private suffix pages.
            self.reset(b, b, b, b, 1, 1, b)
            self.invoke(0, -2)
            self.invoke(1, 0, b)
            for n in set(shapes) - {0}:
                with self.context(n):
                    x = self.body.embed_input_ids(self.input[:n])
                    h, r = self.body.layers[0](self.pos[:n], x, None)
                    self.a4[1](self.pos[:n], h, r, tail=True)
                    greedy_ids(self.model, h)
            stream.synchronize()
            g.capture_begin(pool=self.pool)
            try:
                with conditional_capture(self.pool) as graph:
                    graph.reuse_sibling_streams()
                    if packed:
                        arms = self.discrete(graph, shapes, key[2], key)
                    elif not separate:
                        trunk = graph.new_handle() if queued else 0
                        self.invoke(5, int(queued), handle=trunk)
                    if queued:

                        def branch(i, handle):
                            forward = retain and i < 15 and i % 2 == 0
                            bodies = [
                                lambda n=n: self.stage(i, n, forward=forward and n == b) if n else None
                                for n in shapes
                            ]
                            if retain and 0 < i < 16:
                                bodies.extend([
                                    lambda: None,
                                    lambda: self.stage(i, b, forward=forward, retained=True),
                                ])
                            graph.capture_switch(handle, *bodies)

                        def high(start, end):
                            for i in range(start, end):
                                handle = graph.new_handle()
                                self.invoke(9 if retain else 0, i, handle=handle, x=self.scores)
                                branch(i, handle)

                        def advance_trunk(start=0):
                            # Check for remaining work at a uniform stride.
                            # Every layer still evaluates its own gate.
                            stop = (start // 2 + 1) * 2
                            high(start, stop)
                            if stop == 16:
                                return
                            downstream = graph.new_handle()
                            self.invoke(7, stop, handle=downstream, x=self.scores)
                            graph.capture_if_else(downstream, lambda: advance_trunk(stop), lambda: None)

                        if not separate:
                            graph.capture_if_else(trunk, advance_trunk, lambda: None)
                        handle = graph.new_handle()
                        arms = []
                        if separate:
                            self.invoke(8, int(loop), handle=handle, x=self.handles[key][-1 - int(loop):])
                        else:
                            self.invoke(0, 32, handle=handle)

                        def grouped():
                            arms.extend(graph.new_handle() for _ in range(16))
                            self.invoke(6, 0, len(arms), x=self.handles[key])
                            for slot, arm in enumerate(arms):
                                branch(slot + 17 if slot < 15 else 16, arm)

                        def homogeneous(d):
                            # Append new rows after any earlier starts. All B
                            # are active at this layer, no further joins.
                            self.invoke(1, 16 + d, b)
                            x, r = self.x[:b], self.r[:b]
                            with self.context(b):
                                for layer in self.a4[d:]:
                                    x, r = layer(self.pos[:b], x, r, tail=True, out=x)
                                self.sample(x, r, False)

                        def full_trunk():
                            self.stage(0, b, forward=retain)
                            advance_trunk(1)

                        def repeat_trunk():
                            repeat = graph.new_handle()
                            arms.append(repeat)

                            def body():
                                full_trunk()
                                self.invoke(10, 0, handle=repeat)

                            graph.capture_while(repeat, body)

                        def partial_trunk():
                            arm = graph.new_handle()
                            arms.append(arm)
                            branch(0, arm)
                            advance_trunk(1)

                        graph.capture_switch(
                            handle, *[lambda d=d: homogeneous(d) for d in range(1, 16)],
                            grouped,
                            *([repeat_trunk if loop else full_trunk, partial_trunk] if separate else []),
                        )
                    elif not packed:
                        gate = graph.new_handle()
                        self.invoke(0, -2, handle=gate)
                        graph.capture_switch(
                            gate, *[lambda n=n: self.direct(mode, n, graph) if n else None for n in shapes]
                        )
            finally:
                g.capture_end()
        if queued or packed:
            self.handles[key].copy_(torch.tensor(arms, dtype=torch.uint64).view(torch.int64))
        self.graphs[key] = g
        return g
