import ctypes as ct
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

def build():
    lib=ct.CDLL(load("river_grouped_gateup",sources=[str(Path(__file__).with_name('grouped.cu'))],
                    is_python_module=False,extra_cuda_cflags=['-O3','-std=c++17']))
    for fn in (lib.grouped_64,lib.grouped_128):fn.argtypes=[ct.c_void_p]*9+[ct.c_int]*4+[ct.c_float]
    return lib

def check(lib):
    device='cuda'
    opts=dict(device=device)
    rng=torch.Generator(device=device).manual_seed(1221)
    k,n=2048,16384
    wt=torch.randint(-2**31,2**31,(n//256,k//32,16,32,2),dtype=torch.int32,generator=rng,**opts)
    bits=torch.arange(0,32,4,**opts,dtype=torch.int32)
    values=wt.transpose(1,2).reshape(n//16,k//32,8,4,2)
    signed=(((values[...,None]>>bits)&15)^8)-8
    w=signed.permute(0,4,2,1,3,5).reshape(n,k).float()
    ws=torch.randint(1,5,(n//256,k//128,256),generator=rng,**opts).bfloat16()/128
    w*=ws.transpose(1,2).reshape(n,-1).repeat_interleave(128,1)
    for b in [16,32,48,64,96,128]:
        for group in [64,128]:
            norm=torch.randint(-6,7,(k,),generator=rng,**opts).bfloat16()
            norm[0::group]=-7
            norm[1::group]=8
            x=(2*torch.randint(0,2,(b,k),generator=rng,**opts)-1).bfloat16()
            x[:,0::group]=1
            x[:,1::group]=1
            r=torch.zeros_like(x)
            lo=x.new_empty((b,k//2))
            sc=x.new_empty((b,k//32),dtype=torch.float32)
            y=x.new_empty((b,n))
            fn=getattr(lib,'grouped_'+str(group))
            args=[x,r,norm,wt,ws,lo,sc,y]
            assert not fn(torch.cuda.current_stream().cuda_stream,*[a.data_ptr() for a in args],b,n,2,22,0.)
            assert torch.equal(x,r) and torch.equal(sc,torch.ones_like(sc))
            ref=((x*norm).float()@w.T).bfloat16()
            torch.testing.assert_close(ref,y,rtol=0,atol=0)
    print("G64/G128 all scales, residual, expanded INT4 output match independent dense reference",flush=True)
if __name__=="__main__":check(build())
