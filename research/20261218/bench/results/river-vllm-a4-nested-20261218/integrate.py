"""Opt-in W4A4 projections on both the indexed and all-low native V2 graphs."""
from unittest.mock import patch
from contextlib import ExitStack
from nested import base,encode,rebuild
from pathlib import Path
import os
import json
import sys
import torch
from native4 import Project
import speed
from river_vllm import native, row_decode
from river_vllm.runtime import build_llm

class Layer4:
    def __init__(self,layer,configs,b,lib):
        self.layer=layer
        a=layer.self_attn
        self.ops=[]
        for hi,lo in [(a.qkv_proj,layer.quant_attn.qkv_proj),(a.o_proj,layer.quant_attn.o_proj),
                      (layer.mlp.gate_up_proj,layer.quant_mlp.gate_up_proj),
                      (layer.mlp.down_proj,layer.quant_mlp.down_proj)]:
            op=Project(hi.weight,lo.qweight,lo.scales,lib)
            op.b=b
            op.key=f'{b}-{op.k}-{op.n}'
            self.ops.append(op)
        self.configs=configs

    def __call__(self,positions,hidden,residual,plan=None,*,tail=False,out=None):
        layer=self.layer
        a=layer.self_attn
        def apply(i,x,dest=None):
            op=self.ops[i]
            cfg=self.configs[op.key]['tail' if tail else 'mixed']
            return op(x,plan,tail=tail,out=dest,gated=i==3 and not tail,config=cfg)
        x,r=layer.input_layernorm(hidden,residual)
        q,k,v=apply(0,x).split((a.q_size,a.kv_size,a.kv_size),-1)
        q,k=a.rotary_emb(positions,q,k)
        x=apply(1,a.attn(q,k,v))
        x,r=layer.post_attention_layernorm(x,r)
        gu=apply(2,x)
        return apply(3,layer.mlp.act_fn(gu) if tail else gu,out),r

    def pure(self,positions,hidden,residual):
        return self(positions,hidden,residual,tail=True)


def build(mode,b,t,*,name='native',async_mode=True):
    lib=os.getenv('LIB4','a4')
    configs=json.loads(Path(__file__).with_name(os.getenv('CONFIG4','config.json')).read_text())
    capture=native.NativeGraphRiverRunner.capture_model
    @torch.inference_mode()
    def prepare(runner,**kwargs):
        body=runner.get_model().model
        if not hasattr(body,'tail_case'):
            assert body.options['threshold'] in (.8,1.)
            body.reconstructed=[]
            for i,layer in enumerate(body.layers[1:],1):
                obj=Layer4(layer,configs,b,lib)
                if name.startswith('r'):
                    bits=int(name[1])
                    hi=[layer.self_attn.qkv_proj,layer.self_attn.o_proj,layer.mlp.gate_up_proj,layer.mlp.down_proj]
                    for mod,op in zip(hi,obj.ops,strict=True):
                        q=base(op)
                        y=rebuild(q,*encode(mod.weight,q,op.scale,bits))
                        body.reconstructed.append((mod,torch.nn.Parameter(y,requires_grad=False)))
                layer.integer_layer=obj
                layer._forward_quant=obj.pure
                assert torch.equal(body._norm_for(i).weight,body.norm.weight)
                for norm in ('input_layernorm','post_attention_layernorm'):
                    assert torch.equal(getattr(layer,norm).weight,getattr(layer,'quant_'+norm).weight)
            body.tail_case=name
        # Decode graph holds pointers to the new tensors. Restore prefill parameters
        # before returning, retaining both sets for the lifetime of the graph.
        with ExitStack() as stack:
            for mod,w in body.reconstructed:
                stack.enter_context(patch.object(mod,'weight',w))
            print("decode-only rebuilt",len(body.reconstructed),name)
            return capture(runner,**kwargs)
    def make(layer,**kwargs):
        return layer.integer_layer
    with patch.object(native.NativeGraphRiverRunner,'capture_model',prepare),patch.object(row_decode,'MixedLayer',make):
        llm=build_llm(speed.archive.MODEL,tokenizer=speed.archive.TOKENIZER,threshold=t,
                      capture_sizes=(b,),decode_graph=mode,async_scheduling=async_mode)
    return llm

if __name__=='__main__':
    b=int(sys.argv[1])
    variant=sys.argv[2]
    os.environ['VARIANT']=variant
    if variant=='native':
        speed.build=build
    else:
        raise ValueError(variant)
    speed.main('latched' if b==1 else 'hetero',b,.8,int(sys.argv[3]))
