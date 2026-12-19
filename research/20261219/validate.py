"""Compare CUDA SWITCH and the small-row path to independent stable ranks and the general kernels."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.forward_context import get_forward_context, override_forward_context
from river_audit import select_written_kv
from river_vllm import row_decode
from river_vllm.runtime import build_llm
from river_vllm.conditional_decode import normalize_for_cosine
from river_vllm.latched import cosine_scores
from drain import Drain as Switch
from lean import prepare
from engine import build
from river_vllm.paged_gqa import decode_attention
import benchmark as archive


class Track(Switch):
    def forward(self, positions, ids, output, selected_depth):
        if not hasattr(self,'contexts'):
            self.contexts = {}
        self.contexts[len(ids)] = (get_forward_context(), positions, ids, torch.cuda.current_stream())
        super().forward(positions, ids, output, selected_depth)


def reference(dec, slots, pos, ids):
    live = slots >= 0
    depths = torch.where(live, 16, 0)
    h,r = dec.body.embed_input_ids(ids),None
    before = normalize_for_cosine(h, dec.epsilon)
    plan = row_decode.Plan(slots)
    for i,layer in enumerate(dec.body.layers):
        a = (depths > i).nonzero().flatten()
        b = (depths <= i).nonzero().flatten()
        if len(a) == 0:
            plan.rows.fill_(-1)
            plan.rows[:len(ids)] = torch.arange(len(ids),device=ids.device)
            plan.counts[:] = torch.tensor([0,len(ids)],device=ids.device)
            h,r = dec.low_layer(i,pos,h,r,plan)
        elif not (live & (depths <= i)).any().item():
            h,r = layer(pos,h,r)
        else:
            plan.rows.fill_(-1)
            plan.rows[:len(a)] = a
            j = (len(a)+15)//16*16
            plan.rows[j:j+len(b)] = b
            plan.counts[0] = len(a)
            plan.counts[1] = len(b)
            h,r = dec.mixed[i](pos,h,r,plan)
        if i < 15:
            before, scores = cosine_scores(h,r,before)
            depths.masked_fill_((depths == 16) & (scores > dec.rounded_threshold), i+1)
    return dec.body.norm(h,r)[0],depths


def install(worker):
    r = worker.model_runner
    dec = r.river_decoder
    manager = r.cudagraph_manager
    old = manager.run_fullgraph
    group, = r.kv_cache_config.kv_cache_groups
    worker.results = []
    worker.step = 0

    def replay(desc):
        worker.step += 1
        if worker.step % 5 != 2 and worker.step != 1:
            return old(desc)
        cap = desc.num_tokens
        ctx,pos,ids,stream = dec.contexts[cap]
        slots = next(iter(ctx.slot_mapping.values()))
        active = slots >= 0

        def snapshot(h):
            return [h[active].clone(), r.get_model().compute_logits(h[active]),
                    *(select_written_kv(ctx.no_compile_layers[n].kv_cache,ctx.slot_mapping[n])
                      for n in group.layer_names)]
        actual = snapshot(old(desc))
        depth = dec.row_depths[cap].clone()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(stream), override_forward_context(ctx):
            with decode_attention(dec.body,cap):
                ref_h, d = reference(dec, slots, pos, ids)
            expected = snapshot(ref_h)
        current.wait_stream(stream)
        assert torch.equal(depth,d), (depth,d)
        assert len(actual) == 18
        assert all(torch.equal(x,y) for x,y in zip(actual,expected)), [
            (x-y).abs().max().item() for x,y in zip(actual,expected)]
        top = actual[1].argmax(-1)
        worker.results.append(dict(cap=cap,step=worker.step,rows=len(top),
                                   depth=depth.tolist(), matched=True))
        return old(desc)
    manager.run_fullgraph = replay


def fetch(worker):
    return worker.results


if __name__ == '__main__':
    import sys
    from speed import schedule
    b = int(sys.argv[1])
    torch.set_num_threads(8)
    prepare()
    with patch.object(row_decode, 'RowDecode', Track):
        llm = build('hetero',b,.60,async_mode=False,decoder=Track)
    data, _ = schedule(b)
    llm.collective_rpc(install)
    for size in (b,b-7,7):
        archive.generate(llm,data['timing'][0][:size],32)
        records, = llm.collective_rpc(fetch)
        (Path(os.environ['RIVER_CASE_DIR'])/'checks.json').write_text(json.dumps(records))
        print('checked',size,len(records),sum(x['rows'] for x in records))
