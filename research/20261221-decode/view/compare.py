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
    # Release unused temporary prefill allocations before building all six graphs.
    torch.cuda.empty_cache()
    s.aux.wait_stream(current)
    print("prefix length",len(s.prefix)*16 if s.prefix is not None else 0,flush=True)
    assert all(layer.fuse_norm for layer in s.a4[1:])
    print("norm type",type(s.a4[1].layer.input_layernorm),flush=True)
    from river_vllm import greedy
    print('model',type(s.model),type(s.model.lm_head.quant_method),s.model.logits_processor.head_dtype,flush=True)
    import hashlib
    src=(HERE/"before.cu").read_bytes()
    path=station.SOURCE.parent / ("ae57969-"+hashlib.sha256(src).hexdigest()+".cu")
    if not path.exists(): path.write_bytes(src)
    assert path.read_bytes()==src
    old_lib=ct.CDLL(load("river_ops_ae57969",sources=[str(path)],is_python_module=False,extra_cuda_cflags=["-O3","-std=c++17"]))
    old_lib.queue_tail.argtypes=[ct.c_void_p]*11+[ct.c_int]*7
    old_lib.queue_norm_tail.argtypes=[ct.c_void_p]*9+[ct.c_int]*4+[ct.c_float]
    versions=sys.argv[4].split(',')
    if s.pmax==6144 and versions==['base','new']:
        # Isolate the additional effect of scale reuse, on the same KV snapshot.
        src=(HERE/"previous.cu").read_bytes()
        path=station.SOURCE.parent/("first-"+hashlib.sha256(src).hexdigest()+".cu")
        if not path.exists():path.write_bytes(src)
        assert path.read_bytes()==src
        first=ct.CDLL(load("river_ops_first",sources=[str(path)],is_python_module=False,extra_cuda_cflags=["-O3","-std=c++17"]))
        first.queue_tail.argtypes=old_lib.queue_tail.argtypes
        first.queue_norm_tail.argtypes=old_lib.queue_norm_tail.argtypes
        versions.insert(1,'stage')
    caches={v:({}, {}) for v in versions}
    with torch.inference_mode(),torch.cuda.stream(s.aux):
        for v in versions:
            s.graphs,s.handles=caches[v]
            with ExitStack() as stack:
                if v in ('head','base','stage'):
                    for layer in s.a4[1:]:
                        for attr in ('qkv','o','gate_up','down'):
                            stack.enter_context(patch.object(getattr(layer,attr),'lib',first if v=='stage' else old_lib))
                if v in ('base','ops'):
                    stack.enter_context(patch.object(online_pool,'greedy_ids',lambda model,x:model.compute_logits(x).argmax(-1)))
                else:
                    hit=stack.enter_context(patch.object(greedy,'project_argmax',wraps=greedy.project_argmax))
                for spec in specs:
                    service.trial(s,spec,warm=True)
                if v not in ('base','ops'):
                    print("vocab calls",hit.call_count)
                    assert hit.call_count
                print("warmed",v,len(s.graphs),torch.cuda.mem_get_info(),flush=True)
        fixed={}
        for turn in range(repeats+1):
            for i in list(range(len(specs)))[::(-1)**turn]:
                spec=specs[i]
                for v in versions[::(-1)**turn]:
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
