"""Device timestamps for decomposition only, never include in performance data."""
import ctypes as ct
from pathlib import Path
import station
import clients
import numpy as np
import torch
from torch.utils.cpp_extension import load
from river_vllm.online_pool import DecodePool
from river_vllm.ifelse_bridge import load_extension


class Low:
    def __init__(self, pool, i, layer):
        self.pool, self.i, self.layer = pool, i, layer

    def __call__(self, pos, hidden, residual, *, tail, out=None):
        layer = self.layer.layer
        a = layer.self_attn
        mark=lambda n:self.pool.mark(n,len(pos))
        mark(1000)
        x, r = layer.input_layernorm(hidden, residual)
        mark(1001)
        q, k, v = self.layer.qkv(x,None,tail).split((a.q_size, a.kv_size, a.kv_size), -1)
        mark(1002)
        q, k = a.rotary_emb(pos, q, k)
        mark(1003)
        x = a.attn(q,k,v)
        mark(1004)
        x = self.layer.o(x,None,tail)
        mark(1005)
        x,r=layer.post_attention_layernorm(x,r)
        mark(1006)
        gu=self.layer.gate_up(x,None,tail)
        mark(1007)
        y=self.layer.down(gu,None,tail,gated=True,out=out)
        mark(1008)
        return y,r


class Profile(DecodePool):
    def __init__(self,*args):
        super().__init__(*args)
        path = load("river_stage_marks",sources=[str(Path(__file__).with_name("marks.cu"))], is_python_module=False)
        self.lib_marks = ct.CDLL(path)
        self.label = self.lib_marks.mark
        self.label.argtypes = [ct.c_void_p]*4 + [ct.c_int]*2
        self.buf = torch.zeros((500001,6),dtype=torch.int64,device="cuda")
        self.a4 = [Low(self, j-1, layer) for j,layer in enumerate(self.a4)]
        for i, layer in enumerate(self.body.layers):
            layer.register_forward_pre_hook(lambda m,a,i=i: self.mark(100+i,len(a[0])))
            layer.register_forward_hook(lambda m,a,o,i=i: self.mark(400+i,len(a[0])))

    def mark(self,label,n=0):
        assert not self.label(torch.cuda.current_stream().cuda_stream,self.buf.data_ptr(),
                              self.ctrl.data_ptr(),self.take.data_ptr(),label,n)

    def invoke(self, op, i, n=0, handle=0, x=None, y=None):
        if op in (5,8):
            self.mark(1)
            self.mark(2)
        if op in (0,9):
            self.mark(700 + i + 2, n)
        if op == 1:
            self.mark(500 + i, n)
        if op in (6, 7):
            self.mark(900 + op, n)
        super().invoke(op,i,n,handle,x,y)
        if op in (5,8):
            self.mark(9)
        if op in (0,9):
            self.mark(800 + i + 2, n)
        if op == 1:
            self.mark(600 + i, n)
        if op in (6, 7):
            self.mark(910 + op, n)
        if op == 4:
            self.mark(7)

    def sample(self,h,r,control):
        self.mark(6,len(h))
        y=self.normalized(h,r)[0]
        self.mark(1101,len(h))
        logits=self.model.compute_logits(y)
        self.mark(1102,len(h))
        ids=logits.argmax(-1)
        self.mark(1103,len(h))
        self.invoke(4, int(control), x=ids, y=self.ref)

    def reset(self,*args):
        super().reset(*args)
        self.buf[0].zero_()

    def dump_marks(self,dump):
        m = int(self.buf[0,0])
        assert 0<m<=500000
        np.save(dump.with_name("marks-"+dump.stem[7:]+".npy"),self.buf[1:m+1].cpu().numpy())


def attach(worker, n, steps):
    positions, first, table = worker.snapshot
    worker.pool_bench = Profile(worker, worker.model_runner.river_decoder.inputs[0], positions, first, table, steps)
    return first.tolist(), positions.tolist()


if __name__ == "__main__":
    station.adapt = lambda: None
    station.bridge = load_extension
    station.init = attach
    clients.main()
