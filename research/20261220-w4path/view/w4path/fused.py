"""Original and optimized graphs in the same worker on the same KV snapshot."""
import ctypes as ct
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import station
import clients
import service
import integrated
import numpy as np
import torch
from torch.utils.cpp_extension import load
from river_vllm import online_pool, queue_decode

OUT=station.OUT
HERE=Path(__file__).resolve().parent

def reference(name):
    spec=importlib.util.spec_from_file_location("river_vllm."+name,HERE/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def measure(worker, specs, repeats):
    s = worker.pool_bench
    current=torch.cuda.current_stream()
    s.aux.wait_stream(current)
    print("prefix length",len(s.prefix)*16 if s.prefix is not None else 0,flush=True)
    assert all(layer.fuse_norm for layer in s.a4[1:])
    print("norm type",type(s.a4[1].layer.input_layernorm),flush=True)
    old=reference("old_queue")
    old_attention=reference("old_attention")
    old_lib=ct.CDLL(load("river_ref_w4",sources=[str(HERE/"old.cu")],is_python_module=False,extra_cuda_cflags=["-O3","-std=c++17"]))
    old_lib.queue_tail.argtypes=[ct.c_void_p]*11+[ct.c_int]*7
    original_pool=reference('old_pool')
    original_ops=original_pool._operations()
    original_ops.run.argtypes=s.run.argtypes
    original_ops.run.restype=s.run.restype
    versions=sys.argv[4].split(',') if len(sys.argv)>4 else ['old','gemm','both']
    caches={v:({}, {}) for v in versions}
    with torch.inference_mode(),torch.cuda.stream(s.aux):
        for v in versions:
            s.graphs,s.handles=caches[v]
            with ExitStack() as stack:
                if v not in ('both', 'projection'):
                    for op in s.a4[1:]:
                        stack.enter_context(patch.object(op,'fuse_norm',False))
                if v=='legacy':
                    stack.enter_context(patch.object(s,'capture',original_pool.DecodePool.capture.__get__(s)))
                    stack.enter_context(patch.object(s,'run',original_ops.run))
                    stack.enter_context(patch.object(original_pool,'decode_attention',old_attention.decode_attention))
                if v in ('legacy','old','gqa'):
                    stack.enter_context(patch.object(queue_decode.Projection,'__call__',old.Projection.__call__))
                    for op in s.a4[1:]:
                        for attr in ('qkv','o','gate_up','down'):
                            stack.enter_context(patch.object(getattr(op,attr),'lib',old_lib))
                if v in ('old','gemm','projection'):
                    stack.enter_context(patch.object(online_pool,'decode_attention',lambda body,b,**kw:old_attention.decode_attention(body,b)))
                for spec in specs:
                    if spec[0]=='pool' or v=='both':
                        service.trial(s,spec,warm=True)
                print("warmed",v,len(s.graphs),torch.cuda.mem_get_info(),flush=True)
        fixed={}
        for turn in range(repeats+1):
            for i in list(range(len(specs)))[::(-1)**turn]:
                spec=specs[i]
                for v in versions[::(-1)**turn]:
                    if spec[0]!='pool' and v!='both':
                        continue
                    s.graphs,s.handles=caches[v]
                    before=len(s.graphs)
                    out=OUT/f"events-{v}-{i:03}-{turn:02}.npz"
                    rec,data=service.trial(s,spec,dump=out)
                    assert len(s.graphs)==before
                    for field in ('tokens','depths','trace'):
                        key=i,field
                        if key not in fixed:
                            fixed[key]=data[field].copy()
                        diff=np.count_nonzero(fixed[key]!=data[field])
                        assert not diff,(turn,i,v,field,diff)
                    (OUT/f"run-{v}-{i:03}-{turn:02}.json").write_text(json.dumps(rec))
                    print(turn,i,v,*spec[:4],*(round(rec[k],4) for k in ('rate','mean','p99','depth')),flush=True)
    current.wait_stream(s.aux)

if __name__=='__main__':
    station.adapt=lambda:None
    station.bridge=integrated.load_extension
    station.init=integrated.attach
    service.measure=measure
    clients.main()
