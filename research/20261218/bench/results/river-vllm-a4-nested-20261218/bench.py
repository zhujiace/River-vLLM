"""Paired, same-stream graph replay. Real Gate/Up, seeded inputs, shuffled routing."""
from pathlib import Path
import copy
import ctypes as ct
import json
import os
from statistics import median
import sys
from types import SimpleNamespace

import numpy as np
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales
from reader import tensor
from layout import stripe
from native4 import Project, load

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ['RIVER_CASE_DIR'])
K,N=2048,16384

def device(arr):
    return torch.from_numpy(np.ascontiguousarray(arr)).cuda()

def setup(layer):
    def get(suffix):
        block='mlp' if suffix=='weight' else 'quant_mlp'
        return np.concatenate([tensor(f'model.layers.{layer}.{block}.{p}_proj.{suffix}') for p in ('gate','up')],axis=0 if suffix=='weight' else 1)
    w=device(get('weight').view('i2')).view(torch.bfloat16)
    raw=device(get('qweight').view('i4'))
    scale=device(get('scales')).bfloat16()
    q=ops.gptq_marlin_repack(raw,size_k=K,size_n=N,num_bits=4,is_a_8bit=False)
    proj=Project(w,q,marlin_permute_scales(scale,K,N,128),'few')
    stripe(proj)
    codes=((raw.t()[:,:,None]>>(torch.arange(8,device='cuda')*4).int())&15).byte().reshape(N,K)^8
    unpacked=((proj.low.view(N//256,K//32,16,8,4,2,1)>>(torch.arange(8,device='cuda')*4).int())&15).byte()
    assert torch.equal(unpacked.permute(0,2,5,3,1,4,6).reshape(N,K),codes)
    assert torch.equal(proj.scale.transpose(0,1).reshape_as(scale),scale)
    return w,proj,codes.view(N//256,16,2,8,K//16,2,4,2).permute(0,4,1,3,6,2,5,7).contiguous().view(-1)

def plan(b,h):
    ix=torch.randperm(b,device='cuda',dtype=torch.int32)
    rows=ix.new_full((b+32,),-1)
    rows[:h]=ix[:h]
    start=(h+15)//16*16
    rows[start:start+b-h]=ix[h:]
    return SimpleNamespace(rows=rows,counts=rows.new_tensor([h,b-h]))

def runner(op,x,p,lib,config):
    clone=copy.copy(op)
    clone.fn=load(lib)
    return lambda:clone(x,p,config=(2,config))

def time_graph(fns,rounds=7,repeat=32):
    graphs={}
    stream=torch.cuda.current_stream()
    for name,fn in fns.items():
        for _ in range(3):fn()
        g=torch.cuda.CUDAGraph()
        stream.synchronize()
        g.capture_begin()
        for _ in range(4):fn()
        g.capture_end()
        graphs[name]=g
        for _ in range(4):g.replay()
    times={k:[] for k in graphs}
    keys=list(graphs)
    for j in range(rounds):
        order=keys[j%len(keys):]+keys[:j%len(keys)]
        for key in order[::(-1 if j%2 else 1)]:
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(repeat//4):graphs[key].replay()
            end.record()
            end.synchronize()
            times[key].append(1000*start.elapsed_time(end)/repeat)
    return times

from nested import encode,rebuild

def mma_order(x):
    return x.reshape(N//256,16,2,8,K//16,2,4,2).permute(0,4,1,3,6,2,5,7).contiguous()

def packed(w,op,codes,bits,lib='nested'):
    q=codes.reshape(N//256,K//16,16,8,4,2,2,2).permute(0,2,5,3,1,6,4,7).reshape(N,K//128,128)
    q=((q^8).to(torch.int8)-8)
    s=op.scale.transpose(0,1).reshape(K//128,N)
    gain,t,r=encode(w,q,s,bits)
    ref=copy.copy(op)
    ref.high=mma_order(rebuild(q,gain,t,r))
    res=mma_order(r+(1<<(bits-1))).view(torch.uint8).flatten()
    if bits==4:
        if lib=='remap':
            res=res.view(-1,4,2).transpose(1,2).contiguous().flatten()
        res=res[::2]|(res[1::2]<<4)
    step=t.squeeze(-1).reshape(N//256,256,K//128).transpose(1,2).contiguous()
    new=copy.copy(op)
    if lib=='remap':
        shifts=torch.arange(8,device='cuda',dtype=torch.int32)*4
        v=((op.low.reshape(-1,4,2,1)>>shifts)&15).view(-1,4,2,4,2)
        new.low=(v.permute(0,3,2,4,1).reshape(-1,8)<<shifts).sum(-1,dtype=torch.int32).view_as(op.low)
    new.high=torch.cat([res,step.view(torch.uint8).flatten()])
    fn=ct.CDLL(str(ROOT/'kernel'/f'{lib}.so')).restore
    fn.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
    xx=torch.empty_like(ref.high)
    rc=fn(torch.cuda.current_stream().cuda_stream,new.high.data_ptr(),new.low.data_ptr(),op.scale.data_ptr(),xx.data_ptr(),N*K//256,bits)
    assert rc==0,rc
    diff=(xx.view(torch.int16)!=ref.high.view(torch.int16)).sum().item()
    print('bits',bits,'bytes',new.high.nbytes+op.low.nbytes+op.scale.nbytes,'errors',diff)
    assert diff==0
    return ref,new

def main(layers,lib):
    torch.manual_seed(252)
    results=[]
    for i in layers:
        w,op,codes=setup(i)
        variants={b:packed(w,op,codes,b,lib) for b in (4,7)}
        for b in (64,128):
            x=torch.randn((b,K),device='cuda',dtype=w.dtype)
            for l in (1,6,8,9,12,15):
                p=plan(b,b-l)
                fns={'old':runner(op,x,p,'few',424),'bf':lambda:torch.nn.functional.linear(x,w)}
                for bits,(ref,new) in variants.items():
                    oracle=runner(ref,x,p,'few',424)
                    fns[f'dense{bits}']=oracle
                    y=oracle().view(torch.int16)
                    for code in (212,412,414,424):
                        run=runner(new,x,p,lib,bits*1000+code)
                        assert torch.equal(run().view(torch.int16),y),(i,b,l,bits,code)
                        fns[f'{bits}{code}']=run
                if l not in (6,12):continue
                times=time_graph(fns)
                us={k:round(median(v),3) for k,v in times.items()}
                print(i,b,l,us)
                results.append(dict(layer=i,b=b,l=l,times=times,us=us))
                (OUT/'result.json').write_text(json.dumps(results))
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main([7,2,11],sys.argv[1] if len(sys.argv)>1 else 'nested')
