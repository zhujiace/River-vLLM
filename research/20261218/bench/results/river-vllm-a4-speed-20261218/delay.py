"""Exploratory delayed switch at d>=12. Record the first crossing; commit it at or after 12."""
import os
import sys
from unittest.mock import patch

import torch
from vllm.forward_context import get_forward_context
from vllm.utils import torch_utils
from river_vllm import row_decode
from river_vllm.conditional_decode import normalize_for_cosine
from river_vllm.latched import cosine_scores
from river_vllm.ifelse_bridge import conditional_capture
from river_vllm.paged_gqa import decode_attention
from integrate import build
import speed

class Delayed(row_decode.RowDecode):
    def forward(self,positions,ids,output,selected_depth):
        slots=next(iter(get_forward_context().slot_mapping.values()))
        plan=row_decode.Plan(slots)
        self.row_depths[len(ids)]=plan.depths
        body=self.body
        def choose(flag,yes,no):
            handle=dispatcher.new_handle()
            dispatcher.set_handle(handle,flag)
            dispatcher.capture_if_else(handle,yes,no)
        def finish(h,r):
            output.copy_(body.norm(h,r)[0])
        def step(d,h,r,before,maximum=None):
            if d==16:
                finish(h,r)
                return
            after,score=cosine_scores(h,r,before)
            if maximum is not None:
                score=torch.maximum(maximum,score)
            if d<12:
                x,y=body.layers[d](positions,h,r)
                step(d+1,x,y,after,score)
                return
            if d==12:
                plan.depths.fill_(16)
            plan.update(score,self.rounded_threshold,d)
            def tail():
                x,y=h,r
                for i in range(d,16):
                    x,y=self.low_layer(i,positions,x,y,plan)
                finish(x,y)
            def advance():
                x=torch.empty_like(h)
                def call(mixed):
                    if mixed:
                        _,y=self.mixed[d](positions,h,r,plan,out=x)
                    else:
                        z,y=body.layers[d](positions,h,r)
                        x.copy_(z)
                    r.copy_(y)
                choose(plan.all_high,lambda:call(False),lambda:call(True))
                step(d+1,x,r,after)
            choose(plan.all_low,tail,advance)
        with patch.object(torch_utils,'current_stream',return_value=torch.cuda.current_stream()), \
             decode_attention(body,len(ids)),conditional_capture(self.pool) as dispatcher:
            x=body.embed_input_ids(ids)
            before=normalize_for_cosine(x,self.epsilon)
            h,r=body.layers[0](positions,x,None)
            step(1,h,r,before)
        selected_depth.copy_(plan.depths.max())

if __name__=='__main__':
    speed.build=build
    os.environ['VARIANT']='delay12'
    with patch.object(row_decode,'RowDecode',Delayed):
        speed.main('hetero',int(sys.argv[1]),.8,2)
