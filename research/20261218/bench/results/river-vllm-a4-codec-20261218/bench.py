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

def r8(layer,op,codes,mode):
    rows=json.loads((ROOT/'raw.json').read_text())
    lut=np.zeros(64,'u4')
    for i,name in enumerate(['gate','up']):
        row=next(r for r in rows if r['layer']==layer and r['part']==name)
        lut[i*16:(i+1)*16]=np.asarray(row['modes']['8']['base'])[np.arange(16)^8]
    q=codes.cpu().numpy().reshape(2,-1)
    bits=op.high.view(torch.int16).cpu().numpy().view('u2').reshape(2,-1)
    delta=(bits-lut[q+np.array([[0],[16]])]).astype('u2').ravel()
    pieces=[]
    if mode in (4,5,6,7):
        mag=(bits&32767).reshape(-1,256)
        cold=((mag<0x3640)|(mag>=0x3e40)).any(1)
        idx=(cold.cumsum()*cold).astype('u4')
        flat=bits.reshape(-1,256)
        delta12=(flat-0x3640)&0x87ff
        if mode>=6:
            bad=(mag<0x3640)|(mag>=0x3e40)
            cold=bad.sum(1)>1
            idx=((cold.cumsum()|0x80000000)*cold).astype('u4')
            rows,cols=np.where(bad&~cold[:,None])
            xor=(delta12+0x3640)^flat
            idx[rows]=(cols<<16)|xor[rows,cols]
        x=delta12.view('u4').reshape(-1,32,4)
        z=x[:,:,3]
        x[:,:,0]|=(z&0x000f000f)<<11
        x[:,:,1]|=(z&0x00f000f0)<<7
        x[:,:,2]|=((z&0x07000700)<<3)|((z&0x80008000)>>1)
        hot=np.concatenate([x[:,:,:2].reshape(-1,64),x[:,:,2]],1)
        print('cold',int(cold.sum()),'of',len(cold))
        if mode in (4,7):
            raw=flat[cold].view('u4').reshape(-1,32,4)
            hot[cold,:64]=raw[:,:,:2].reshape(-1,64)
            hot[cold,64:]=raw[:,:,2]
            tail=raw[:,:,3].copy().view('u1').ravel()
        else:
            d=delta.reshape(-1,256)[cold]
            high=(d>>8).astype('u1')
            flags=(high!=0).reshape(-1,32)
            head=np.zeros((len(flags),2),dtype='u4')
            head[:,0]=np.packbits(flags,axis=1,bitorder='little').view('u4').ravel()
            head[1:,1]=flags.sum(1,dtype='u4').cumsum(dtype='u4')[:-1]
            head[:,1]+=np.repeat((len(idx)-np.flatnonzero(cold))*384-320,8).astype('u4')
            hot[cold,:64]=d.astype('u1').view('u4')
            hot[cold,64:80]=head.reshape(-1,16)
            hot[cold,80:]=0
            tail=np.concatenate([high[high!=0],np.zeros(128,'u1')])
        return device(np.concatenate([lut.view('u1'),idx.view('u1'),hot.view('u1').ravel(),tail]))
    if mode==3:
        mag=(bits&32767).reshape(-1,256)
        cold=((mag<0x3700)|(mag>=0x3f00)).any(1)
        delta=delta.reshape(-1,256)[cold].ravel()
        idx=np.where(cold,(cold.cumsum()-1)|0x80000000,(~cold).cumsum()-1).astype('u4')
        lut[32:34]=[(~cold).sum(),cold.sum()]
        x=(bits.reshape(-1,256)[~cold]-0x3700).view('u4').reshape(-1,32,4)
        z=x[:,:,3]
        x[:,:,0]|=(z&0x000f000f)<<11
        x[:,:,1]|=(z&0x00f000f0)<<7
        x[:,:,2]|=((z&0x07000700)<<3)|((z&0x80008000)>>1)
        hot=np.concatenate([x[:,:,:2].reshape(-1,64),x[:,:,2]],1)
        pieces=[idx.view('u1'),hot.view('u1').ravel()]
        print("cold",int(cold.sum()),"of",len(cold))
    high=(delta>>8).astype('u1')
    flags=(high!=0).reshape(-1,32)
    head=np.zeros((len(flags),2),dtype='u4')
    head[:,0]=np.packbits(flags,axis=1,bitorder='little').view('u4').ravel()
    head[1:,1]=flags.sum(1,dtype='u4').cumsum(dtype='u4')[:-1]
    return device(np.concatenate([lut.view('u1'),*pieces,delta.astype('u1'),head.view('u1').ravel(),high[flags.ravel()],np.zeros(128,'u1')]))

def encoded(layer,op,codes,mode):
    data=r8(layer,op,codes,mode)
    other=copy.copy(op)
    other.high=data
    other.fn=load('joint')
    restore=ct.CDLL(str(ROOT/'kernel/light.so')).unpack_all
    restore.argtypes=[ct.c_void_p]*4+[ct.c_int]*2
    output=torch.empty_like(op.high)
    assert not restore(torch.cuda.current_stream().cuda_stream,data.data_ptr(),op.low.data_ptr(),output.data_ptr(),N*K//256,mode)
    diff=(output.view(torch.int16)!=op.high.view(torch.int16)).sum().item()
    print('layer',layer,'mode',mode,'restored bit errors',diff,'bytes',data.nbytes+op.low.nbytes+op.scale.nbytes)
    assert not diff
    return other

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

def cases(b,h,w,proj,enc,configs):
    x=torch.randn((b,K),device='cuda',dtype=w.dtype)
    p=plan(b,h)
    lib,code=('few',424) if b-h<16 else ('late',122 if b==64 else 144) if h<16 else ('stripe',212 if b==64 else 224)
    fns={'bf':lambda:torch.nn.functional.linear(x,w),'old':runner(proj,x,p,lib,code)}
    for code in configs:
        fns[str(code)]=runner(enc[code//1000] if code>=1000 else proj,x,p,'light' if b-h<16 else 'joint',code)
    ref=fns['old']().view(torch.int16)
    for key,fn in fns.items():
        if key=='bf':continue
        actual=fn().view(torch.int16)
        assert torch.equal(ref,actual),(key,b,h,(ref!=actual).sum().item())
    return fns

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

def run(layers,configs,splits,rounds=7):
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_properties(0))
    data=[]
    for layer in layers:
        w,proj,codes=setup(layer)
        enc={i:encoded(layer,proj,codes,i) for i in sorted({v//1000 for v in configs}-{0})}
        for b,h in splits:
            fns=cases(b,h,w,proj,enc,configs)
            times=time_graph(fns,rounds)
            us={k:round(median(v),3) for k,v in times.items()}
            print(layer,b,h,us)
            data.append(dict(layer=layer,b=b,h=h,us=us,times=times))
            (OUT/'result.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    torch.manual_seed(418)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        run([7],[m*1000+z for m in [0,4,5,6,7] for z in [414,424,212,412]],[(64,58),(128,116),(64,52),(128,122)])
