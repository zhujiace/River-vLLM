"""SM86 integer GEMMs for River's G32 affine activations and G128 GPTQ weights."""
import ctypes as ct
from pathlib import Path
from functools import cache
import torch
from river_vllm.hetero import pack_weights

@cache
def load(name):
    lib=ct.CDLL(str(Path(__file__).parent/'kernel'/f'{name}.so'))
    fn=lib.project4
    fn.argtypes=[ct.c_void_p]*11+[ct.c_int]*7
    fn.restype=ct.c_int
    return fn


def repack(q,s,k,n):
    # In Marlin each int holds two N columns separated by 8 and four K values.
    assert q.shape==(k//16,n*2) and s.shape==(k//128,n)
    v=q.reshape(k//16,n//64,32,4).permute(1,3,0,2).reshape(n//16,k//16,8,4)
    shifts=torch.tensor([0,16,4,20,8,24,12,28],device=q.device,dtype=q.dtype)
    z=((v[...,None]>>shifts)&15)^8
    # [N16,K16,N8,4,N-half,K-half,2] -> [N16,K32,N8,K8,N-half,8]
    z=z.view(n//16,k//32,2,8,4,2,2,2).permute(0,1,3,2,6,5,4,7)
    packed=(z.reshape(n//16,k//32,32,2,8)<<(torch.arange(8,device=q.device,dtype=q.dtype)*4)).sum(-1,dtype=torch.int32)
    return packed.contiguous(),s.view(-1,8,8).transpose(1,2).contiguous().view_as(s)


class Project:
    def __init__(self,w,q,s,lib='a4'):
        self.n,self.k=w.shape
        assert w.is_cuda and w.dtype==s.dtype==torch.bfloat16 and q.dtype==torch.int32
        assert self.n%64==0 and self.k%128==0
        self.high=pack_weights(w,q)[0]
        self.low,self.scale=repack(q,s,self.k,self.n)
        self.fn=load(lib)
        self.config=(4,2)

    def prepare_affine(self):
        # Column sums are exact signed 16-bit values in [-256,224].
        n,k=self.n,self.k
        packed=self.low.view(n//16,k//32,8,4,2)
        sums=torch.zeros_like(packed)
        for sh in range(0,32,4):
            sums+=(((packed>>sh)&15)^8)-8
        sums=sums.sum(3,dtype=torch.int32).permute(1,0,3,2).contiguous().view(-1)
        self.scale=torch.cat((self.scale.view(-1),sums.short().view(torch.bfloat16)))

    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        m=x.size(0)
        k,n=self.k,self.n
        assert x.shape==(m,k*(1+int(gated))) and x.is_contiguous()
        assert x.dtype==torch.bfloat16 and x.device==self.high.device and 1<=m<=128
        assert not (tail and gated)
        rows=counts=None
        if not tail:
            assert plan.rows.numel()>=((m+15)//16+1)*16 and plan.counts.numel()>=2
            assert plan.rows.dtype==plan.counts.dtype==torch.int32
            rows,counts=plan.rows,plan.counts
        size=((m+15)//16+int(not tail))*16
        high=None if tail else x.new_empty((size,k))
        low=x.new_empty((size,k//4 if self.fn is load("affine") else k//2))
        affine = self.fn is load('affine')
        if affine:
            assert self.scale.numel()==n*(k//128+k//32) and m in (64,128) and not tail
        a=x.new_empty((size,k//32*(2 if affine else 1)),dtype=torch.float32)
        y=x.new_empty((m,n)) if out is None else out
        assert y.shape==(m,n) and y.dtype==x.dtype and y.is_contiguous()
        args=[x,self.high,self.low,self.scale,rows,counts,high,low,a,y]
        rc=self.fn(torch.cuda.current_stream().cuda_stream,*[v.data_ptr() if v is not None else None for v in args],
                   m,k,n,tail,gated,*(config or self.config))
        if rc: raise RuntimeError(f'CUDA error {rc}')
        return y
