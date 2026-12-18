"""One stable partition and CUDA Graph SWITCH per depth. No host count readback."""
import ctypes as ct
from functools import cache
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load
from vllm.forward_context import get_forward_context
from vllm.utils import torch_utils
from river_vllm import row_decode
from river_vllm.paged_gqa import decode_attention
from river_vllm.latched import cosine_scores
from river_vllm.conditional_decode import normalize_for_cosine
import lean_ops
import speed

kernel=Path(__file__).parent/'kernel'

@cache
def prepare():
    bridge=load("river_a4_switch5_1218",sources=[str(kernel/'switch5.cpp')],with_cuda=True,extra_cflags=['-O2'])
    bridge.check_allocator()
    op=ct.CDLL(str(kernel/'route5.so')).launch_route
    op.argtypes=[ct.c_void_p]*6+[ct.c_float,ct.c_int,ct.c_uint64,ct.c_int]
    op.restype=ct.c_int
    return bridge,op

class Switch(row_decode.RowDecode):
    def forward(self,positions,ids,output,selected_depth):
        bridge,route=prepare()
        slots=next(iter(get_forward_context().slot_mapping.values()))
        b=len(ids)
        assert b in (64,128) and slots.is_contiguous() and slots.dtype==torch.int64 and len(slots)==b
        plan=row_decode.Plan(slots)
        self.row_depths[b]=plan.depths
        body=self.body
        root=torch.cuda.current_stream(ids.device)
        with patch.object(torch_utils,'current_stream',return_value=root),decode_attention(body,b):
            graph=bridge.Capture(self.pool)
            try:
                x=body.embed_input_ids(ids)
                before=normalize_for_cosine(x,self.epsilon)
                x,r=body.layers[0](positions,x,None)
                for i in range(1,body.end_layer):
                    before,scores=cosine_scores(x,r,before)
                    assert scores.dtype==torch.bfloat16 and scores.is_contiguous()
                    handle=graph.new_handle()
                    rc=route(root.cuda_stream,*[z.data_ptr() for z in
                             (scores,slots,plan.depths,plan.rows,plan.counts)],self.rounded_threshold,i,handle,b)
                    if rc:raise RuntimeError(f'Routing failed with {rc}')
                    dest=torch.empty_like(x)
                    def high():
                        y,res=body.layers[i](positions,x,r)
                        dest.copy_(y)
                        r.copy_(res)
                    def mixed():
                        y,res=self.mixed[i](positions,x,r,plan,out=dest)
                        r.copy_(res)
                    def low():
                        y,res=self.mixed[i](positions,x,r,plan,tail=True,out=dest)
                        r.copy_(res)
                    def small():
                        plan.small=True
                        try:
                            mixed()
                        finally:
                            plan.small=False
                    def late():
                        plan.late=True
                        try:
                            mixed()
                        finally:
                            plan.late=False
                    graph.capture_switch(handle,high,mixed,low,small,late)
                    x=dest
                output.copy_(body.norm(x,r)[0])
                selected_depth.copy_(plan.depths.max())
            finally:
                graph.close()

def build(*args,**kwargs):
    prepare()
    with patch.object(row_decode,'RowDecode',Switch):
        return lean_ops.build(*args,**kwargs)

if __name__=='__main__':
    speed.build=build
    speed.main('hetero',int(sys.argv[1]),.8,int(sys.argv[2]))
