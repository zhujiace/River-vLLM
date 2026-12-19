"""Same vLLM V2 engine, W4A4 packing, FFN, attention and latched row gates."""
from unittest.mock import patch
import sys
import torch
from vllm.utils import torch_utils
from vllm.forward_context import get_forward_context
from river_vllm import queue_decode
from river_vllm.conditional_decode import normalize_for_cosine
from river_vllm.latched import cosine_scores, update_latched
from river_vllm.ifelse_bridge import conditional_capture
from river_vllm.paged_gqa import decode_attention
from river_vllm.runtime import build_llm
import speed


class Control(queue_decode.QueueDecode):
    full = False

    def forward(self, positions, ids, output, selected_depth):
        body = self.body
        slots = next(iter(get_forward_context().slot_mapping.values()))
        self.row_depths[len(ids)] = selected_depth.expand(len(ids))
        seen = torch.empty_like(slots, dtype=torch.bool)
        exits = slots.new_empty((), dtype=torch.bool)
        def end(h,r):
            output.copy_(body.norm(h,r)[0])

        def advance(i, h, r, before):
            h,r = body.layers[i-1](positions,h,r)
            if i == 16:
                selected_depth.fill_(16)
                end(h,r)
                return
            after, scores = cosine_scores(h,r,before)
            update_latched(scores,slots,seen,self.rounded_threshold,i,selected_depth,exits,reset=i==1)
            handle = dispatch.new_handle()
            dispatch.set_handle(handle,exits)
            def finish():
                y,res=h,r
                for op in self.mixed[i:]:
                    y,res=op(positions,y,res,tail=True)
                end(y,res)
            dispatch.capture_if_else(handle,finish,lambda:advance(i+1,h,r,after))

        stream = torch.cuda.current_stream(ids.device)
        with patch.object(torch_utils,'current_stream',return_value=stream), decode_attention(body,len(ids)):
            h,r=body.embed_input_ids(ids),None
            if self.full:
                selected_depth.fill_(16)
                for op in body.layers:
                    h,r=op(positions,h,r)
                end(h,r)
            else:
                with conditional_capture(self.pool) as dispatch:
                    advance(1,h,r,normalize_for_cosine(h,self.epsilon))


def build(mode, b, threshold):
    with patch.object(queue_decode, 'QueueDecode', Control):
        return build_llm(speed.archive.MODEL,tokenizer=speed.archive.TOKENIZER,threshold=threshold,
                         capture_sizes=(b,),decode_graph=mode,async_scheduling=True,queue_policy="tiles")


if __name__=='__main__':
    import os
    Control.full = sys.argv[1]=='full'
    os.environ['VARIANT']=sys.argv[1]
    speed.build=build
    speed.main('hetero',int(sys.argv[2]),int(sys.argv[3])/100,int(sys.argv[4]))
