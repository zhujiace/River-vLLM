import json
import os
import sys
from pathlib import Path
from statistics import median

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear, marlin_permute_scales, marlin_make_workspace_new)
from vllm.scalar_type import scalar_types

OUT = Path(os.environ["RIVER_CASE_DIR"])
SHAPES = [(2048, 3072), (2048, 2048), (2048, 16384), (8192, 2048)]


def setup(k, n, b):
    w = torch.randn(n, k, dtype=torch.bfloat16, device='cuda') * .02
    x = torch.randn(b, k, dtype=w.dtype, device='cuda')
    packed = torch.randint(-2**31, 2**31, (k//8, n), dtype=torch.int, device='cuda')
    scale = (.002 + torch.rand(k//128, n, device='cuda')*.01).bfloat16()
    q = ops.gptq_marlin_repack(packed, size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
    s = marlin_permute_scales(scale, k, n, 128)
    locks = marlin_make_workspace_new(x.device, 4)
    def low(y):
        return apply_gptq_marlin_linear(y, q, s, None, locks, scalar_types.uint4b8, n, k)
    def high(y):
        return torch.nn.functional.linear(y, w)
    def truth():
        segments = [(packed >> (4*i)) & 15 for i in range(8)]
        z = torch.stack(segments, 1).view(k//128,128,n)
        return ((z-8).float()*scale[:,None].float()).bfloat16().view(k,n)
    return x, w, q, s, high, low, truth


def measure(fns, repeat=32):
    stream = torch.cuda.current_stream()
    graphs = {}
    pairs = {key: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for key in fns}
    for key, fn in fns.items():
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        stream.synchronize()
        graph.capture_begin()
        for _ in range(4):
            fn()
        graph.capture_end()
        graphs[key] = graph
        for _ in range(4):
            graph.replay()
    data = {k: [] for k in fns}
    for j in range(5):
        order = list(fns)
        for key in order[j:]+order[:j]:
            start, end = pairs[key]
            start.record()
            for _ in range(repeat//4):
                graphs[key].replay()
            end.record()
        stream.synchronize()
        for key, (start, end) in pairs.items():
            data[key].append(1000 * start.elapsed_time(end) / (4*(repeat//4)))
    return {k: round(median(v), 3) for k,v in data.items()}


def main():
    torch.manual_seed(42)
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    other = torch.cuda.Stream()
    root = torch.cuda.current_stream()
    results = []
    for k,n in SHAPES:
        for b in (64, 128):
            x,w,q,s,high,low, truth = setup(k,n,b)
            gold = truth() if 'custom' in sys.argv else None
            for h in ([0,4,21,40] if 'wide' in sys.argv else [0] if 'low' in sys.argv else [4] if 'quick' in sys.argv else [4,16,1,b//2-1]):
                ix = torch.randperm(b, device='cuda')
                hi, lo = ix[:h], ix[h:]
                def split(parallel=False):
                    out = x.new_empty((b,n))
                    if parallel:
                        other.wait_stream(root)
                    yh = high(x.index_select(0,hi))
                    with torch.cuda.stream(other if parallel else root):
                        yl = low(x.index_select(0,lo))
                    if parallel:
                        root.wait_stream(other)
                    return out.index_copy_(0,hi,yh).index_copy_(0,lo,yl)
                fns = dict(bf=lambda: high(x), w4=lambda: low(x), hi=lambda: high(x[:h]),
                           lo=lambda: low(x[h:]), serial=split, dual=lambda: split(True))
                if h == 0:
                    fns = dict(bf=lambda: high(x), w4=lambda: low(x))
                    split = lambda: low(x[ix]).index_select(0, ix.argsort())
                if 'custom' in sys.argv:
                    from tune import candidates
                    fns.update(candidates(x,w,q,s,ix,h,split(),gold))
                result = dict(k=k,n=n,b=b,h=h,us=measure(fns))
                results.append(result)
                print(result)
                (OUT/'result.json').write_text(json.dumps(results,indent=2))


if __name__ == '__main__':
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main()
