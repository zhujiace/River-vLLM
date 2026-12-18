"""Same R4 high branch for every decode route. Never quantize the prefill."""
import os,sys
from unittest.mock import patch

import torch
from river_vllm.hetero import pack_weights
from river_vllm import native,row_decode
from river_vllm.runtime import build_llm
from contextlib import ExitStack

import lean
import lean_ops
import speed
from bench import packed,mma_order
from nested import base,encode,rebuild
from layout import stripe
from native4 import Project,load
import integrate

class Nested(lean_ops.SmallProject):
    def __init__(self,w,q,s,lib):
        super().__init__(w,q,s,lib)
        signed=base(self)
        gain,t,r=encode(w,signed,self.scale,4)
        restored=rebuild(signed,gain,t,r)
        self.decoded=torch.nn.Parameter(restored,requires_grad=False)
        self.high=pack_weights(restored,q)[0]
        stripe(self)
        self.online=None
        if self.n==16384 and os.environ['NESTED']=='online':
            codes=mma_order((signed+8).byte()^8).flatten()
            ref,new=packed(w,self,codes,4,'remap')
            assert torch.equal(ref.high.view(-1),self.high.view(-1))
            new.fn=load('remap')
            self.online=new
            print('verified fused Gate/Up',new.high.nbytes,new.low.nbytes)
    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        if self.online is not None and not tail and getattr(plan,'small',False):
            return Project.__call__(self.online,x,plan,gated=gated,out=out,config=(2,4414))
        return super().__call__(x,plan,tail=tail,gated=gated,out=out,config=config)

def build(mode,b,t):
    import json
    from pathlib import Path
    configs=json.loads(Path(__file__).with_name('config.json').read_text())
    capture=native.NativeGraphRiverRunner.capture_model
    @torch.inference_mode()
    def prepare(runner,**kwargs):
        body=runner.get_model().model
        if not hasattr(body,'nested_weights'):
            assert body.options['threshold']==.8
            body.nested_weights=[]
            for i,layer in enumerate(body.layers[1:],1):
                obj=integrate.Layer4(layer,configs,b,'a4')
                layer.integer_layer=obj
                layer._forward_quant=obj.pure
                assert torch.equal(body._norm_for(i).weight,body.norm.weight)
                for norm in ('input_layernorm','post_attention_layernorm'):
                    assert torch.equal(getattr(layer,norm).weight,getattr(layer,'quant_'+norm).weight)
                mods=[layer.self_attn.qkv_proj,layer.self_attn.o_proj,layer.mlp.gate_up_proj,layer.mlp.down_proj]
                for mod,op in zip(mods,obj.ops,strict=True):
                    body.nested_weights.append((mod,op.decoded))
        with ExitStack() as stack:
            for mod,decoded in body.nested_weights:
                stack.enter_context(patch.object(mod,'weight',decoded))
            return capture(runner,**kwargs)
    def make(layer,**kwargs):return layer.integer_layer
    lean.prepare()
    with patch.object(integrate,'Project',Nested),patch.object(native.NativeGraphRiverRunner,'capture_model',prepare),patch.object(row_decode,'MixedLayer',make),patch.object(row_decode,'RowDecode',lean.Switch):
        return build_llm(speed.archive.MODEL,tokenizer=speed.archive.TOKENIZER,threshold=t,
                         capture_sizes=(b,),decode_graph=mode,async_scheduling=True)

if __name__=='__main__':
    b=int(sys.argv[1])
    assert b in (64,128) and sys.argv[2] in ('dense','online')
    os.environ['NESTED']=sys.argv[2]
    os.environ['VARIANT']='nested4-'+sys.argv[2]
    speed.build=build
    speed.main('hetero',b,.8,3)
