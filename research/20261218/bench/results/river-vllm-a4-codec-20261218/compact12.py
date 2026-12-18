"""Lossless 12-bit BF16 supplement control with one in-header exception."""
import copy
import ctypes as ct
from pathlib import Path
import torch
from native4 import load

def pack(high):
    assert high.dtype==torch.bfloat16 and high.is_cuda and high.is_contiguous()
    raw=high.view(torch.int16).view(-1,256).int()&65535
    delta=(raw-0x3640)&0x87ff
    patch=(delta+0x3640)^raw
    flags=patch!=0
    wide=flags.sum(1)>1
    pos=flags.int().argmax(1).int()
    index=torch.where(wide,wide.cumsum(0,dtype=torch.int32)|-2147483648,
                      (pos<<16)|patch.amax(1))
    # Mix the last pair into spare exponent bits of the first three pairs.
    values=delta.view(-1,32,4,2)
    last=values[:,:,3]
    values[:,:,0]|=(last&15)<<11
    values[:,:,1]|=(last&240)<<7
    values[:,:,2]|=((last&1792)<<3)|((last&32768)>>1)
    words=delta.short().view(torch.int32).view(-1,32,4)
    complete=high.view(torch.int32).view(-1,32,4)
    words[wide]=complete[wide]
    body=torch.cat([words[:,:,:2].reshape(-1,64),words[:,:,2]],1)
    return torch.cat([index.new_zeros(64),index,body.flatten(),complete[wide][:,:,3].flatten()])

def prepare(op):
    clone=copy.copy(op)
    clone.high=pack(op.high)
    lib='light' if op.n==16384 else 'extend'
    clone.fn=load(lib)
    restore=ct.CDLL(str(Path(__file__).parent/'kernel'/f'{lib}.so')).unpack_all
    restore.argtypes=[ct.c_void_p]*4+[ct.c_int]*2
    output=torch.empty_like(op.high)
    rc=restore(torch.cuda.current_stream().cuda_stream,clone.high.data_ptr(),op.low.data_ptr(),
               output.data_ptr(),op.n*op.k//256,7)
    if rc or not torch.equal(output.view(torch.int16),op.high.view(torch.int16)):
        raise RuntimeError(f'Lossless verification failed for {op.k} x {op.n}, CUDA code {rc}')
    return clone
