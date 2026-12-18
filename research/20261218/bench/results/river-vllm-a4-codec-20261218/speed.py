"""Fixed work, fully occupied batches. Audit is a separate deterministic generation."""
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import mean
import torch
import vllm
from vllm import LLM
from river_vllm.runtime import build_llm
import benchmark as archive

OUT = Path(os.environ['RIVER_CASE_DIR'])


def schedule(b):
    data, hashes = archive.schedules()
    src = data[64]
    if b==1:
        result = {k:[[row] for row in src[k][0][:count]] for k,count in [('warmup',2),('timing',8)]}
        return result,hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
    if b==64:
        return src,hashes[64]
    assert b==128
    result = {}
    for k in ['warmup','timing']:
        rows = src[k]
        result[k] = [rows[i]+rows[i+1] for i in range(0,len(rows),2)]
    return result,hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()


def observe(worker, mode):
    r = worker.model_runner
    m = r.cudagraph_manager
    prev = m.run_fullgraph
    gather = r.gather_batch_req_state
    phases = []
    steps = []
    def track(o,dummy):
        state,uni = gather(o,dummy)
        if not dummy and state is not None:
            flags = state.is_prefilling_np
            phases.append((int(flags.sum()), len(flags), int(state.num_scheduled_tokens.sum())))
        return state,uni
    def audit(desc):
        result = prev(desc)
        n = desc.num_tokens
        if mode=='hetero':
            d = r.river_decoder.row_depths[n].clone()
        elif mode=='latched':
            d = r.river_graph_depths[n].view(1).clone()
        else:
            d = None
        steps.append((n,d))
        return result
    worker.observer = (phases, steps, prev, gather)
    m.run_fullgraph = audit
    r.gather_batch_req_state = track


def fetch(worker):
    phases,steps,prev,gather = worker.observer
    worker.model_runner.cudagraph_manager.run_fullgraph = prev
    worker.model_runner.gather_batch_req_state = gather
    del worker.observer
    return phases, [(n,d.tolist() if d is not None else [16]) for n,d in steps]


def build(mode,b,t):
    if mode=='bf16':
        opts = json.loads(archive.BF16_REFERENCE.read_text())['implementation']['settings']
        opts.pop('worker_extension_cls')
        opts['compilation_config']['cudagraph_capture_sizes'] = [b]
        opts.update(max_num_seqs=b,max_num_batched_tokens=max(32768,832*b),kv_cache_memory_bytes=max(2**31,b*(2**25)),async_scheduling=True)
        return LLM(**opts)
    return build_llm(archive.MODEL,tokenizer=archive.TOKENIZER,threshold=t,
                     capture_sizes=(b,),decode_graph=mode,async_scheduling=True)


def main(mode,b,t,rounds):
    torch.set_num_threads(8)
    print(torch.__version__,torch.version.cuda,vllm.__version__,torch.cuda.get_device_properties(0))
    data,digest = schedule(b)
    llm = build(mode,b,t)
    info, = llm.collective_rpc(archive.inspect)
    print(info)
    assert info['capacities']==[b] and info['num_blocks']==max(4096,64*b)
    out = dict(variant=os.environ.get('VARIANT',mode), mode=mode,b=b,threshold=t,sha256=digest,info=info,rounds=[],audit=[])
    fn = OUT/'result.json'
    for rows in data['warmup']:
        archive.generate(llm,rows,32)
    for j in range(rounds):
        rec = []
        for rows in data['timing']:
            batch = archive.generate(llm,rows,128)
            rec.append(batch)
            print('timing',mode,b,t,j,b*128/batch['wall_s'],mean(x['decode_s'] for x in batch['requests'])/127*1e3)
        out['rounds'].append(rec)
        fn.write_text(json.dumps(out))
    for i,rows in enumerate(data['timing']):
        llm.collective_rpc(observe,args=(mode,))
        batch = archive.generate(llm,rows,128)
        (phases,steps), = llm.collective_rpc(fetch)
        assert phases==[(b,b,sum(len(r['input_ids']) for r in rows))]+[(0,b,b)]*127,phases[:4]
        assert len(steps)==127 and all(n==b for n,_ in steps)
        depths = [d for _,d in steps]
        assert all(len(x)==(b if mode=='hetero' else 1) and min(x)>=1 and max(x)<=16 for x in depths)
        for series in out['rounds']:
            assert [r['token_ids'] for r in series[i]['requests']] == [r['token_ids'] for r in batch['requests']]
        print('audit',i,mean(map(mean,depths)),mean(map(max,depths)))
        out['audit'].append(dict(depths=depths,phases=phases))
        out['peak_bytes'] = torch.cuda.max_memory_allocated()
        fn.write_text(json.dumps(out))


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])/100,int(sys.argv[4]))
