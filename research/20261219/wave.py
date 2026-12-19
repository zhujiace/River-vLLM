"""BF16 producer and W4A4 consumer with bounded waits in one V2 graph replay."""
import ctypes as ct
from functools import cache
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from vllm.forward_context import get_forward_context
from vllm.utils import torch_utils
from river_vllm import row_decode
from river_vllm.streams import _context, _select, _publish
from river_vllm.paged_gqa import decode_attention
from river_vllm.latched import cosine_scores
from river_vllm.conditional_decode import normalize_for_cosine
import lean
import lean_ops
import speed


@cache
def queue_op():
    op = ct.CDLL(str(Path(__file__).parent/'kernel/queue.so')).launch_queue
    op.argtypes = [ct.c_void_p]*5 + [ct.c_float, ct.c_int, ct.c_int, ct.c_uint64, ct.c_int]
    op.restype = ct.c_int
    return op


class Wave(row_decode.RowDecode):
    def warm(self, positions, ids):
        super().warm(positions, ids)
        h = self.body.embed_input_ids(ids)
        _publish(torch.arange(16, dtype=torch.int32, device=ids.device), h, h,
                 torch.empty_like(h), torch.empty_like(h))

    def forward(self, positions, ids, output, selected_depth):
        b = len(ids)
        assert b in (64, 128)
        slots = next(iter(get_forward_context().slot_mapping.values()))
        plan = row_decode.Plan(slots)
        self.row_depths[b] = plan.depths
        body = self.body
        main = torch.cuda.current_stream(ids.device)
        bridge, _ = lean.prepare()
        with patch.object(torch_utils, 'current_stream', return_value=main), decode_attention(body, b):
            graph = bridge.Capture(self.pool)
            try:
                x = body.embed_input_ids(ids)
                before = normalize_for_cosine(x, self.epsilon)
                x, r = body.layers[0](positions, x, None)

                def stage(i, consumer):
                    layer = body.layers[i]
                    call = layer._forward_quant if consumer else layer
                    handle = graph.new_handle()
                    rc = queue_op()(main.cuda_stream, scores.data_ptr(), slots.data_ptr(),
                                    plan.depths.data_ptr(), plan.rows.data_ptr(),
                                    self.rounded_threshold, i, consumer, handle, b)
                    if rc:
                        raise RuntimeError(f'enqueue failed {rc}')

                    def full():
                        h, res = call(positions, x, r)
                        x.copy_(h)
                        r.copy_(res)

                    def compact(cap):
                        rows = plan.rows[:cap]
                        mapped, idx, pos, h, res = _select(rows, slots, positions, x, r)
                        with _context(layer.self_attn.attn.layer_name, mapped, idx):
                            h, res = call(pos, h, res)
                        _publish(rows, h, res, x, r)

                    graph.capture_switch(handle, full, lambda: compact(16), lambda: compact(32),
                                         lambda: compact(64), lambda: compact(b))

                for start in range(1, body.end_layer, self.window):
                    stop = min(body.end_layer, start + self.window)
                    for i in range(start, stop):
                        before, scores = cosine_scores(x, r, before)
                        stage(i, False)
                    for i in range(start, stop):
                        stage(i, True)
                output.copy_(body.norm(x, r)[0])
                selected_depth.copy_(plan.depths.max())
            finally:
                graph.close()


def build(*args, **kwargs):
    lean.prepare()
    with patch.object(row_decode, 'RowDecode', Wave):
        return lean_ops.build(*args, **kwargs)


if __name__ == '__main__':
    batch, threshold, Wave.window, repeats = map(int, sys.argv[1:])
    speed.build = build
    speed.main('hetero', batch, threshold / 100, repeats)
