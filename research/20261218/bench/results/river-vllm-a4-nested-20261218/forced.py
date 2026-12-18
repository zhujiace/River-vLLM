"""B1 teacher-forced paired NLL. Change only the captured BF16 buffers between runs."""
import json
import math
import os
from pathlib import Path
import sys
import torch
from vllm import SamplingParams
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"River-vLLM/tools"))
import integrate
from nested import base,encode,rebuild
from measure_exits import install,finish

frozen=Path('/newdata/Datasets/River-LLM/cross-domain-20261201/frozen.json')
out=Path(os.environ['RIVER_CASE_DIR'])

@torch.inference_mode()
def change(worker,bits):
    body=worker.model_runner.get_model().model
    pairs=body.reconstructed
    assert len(pairs)==60
    different=0
    for i,layer in enumerate(body.layers[1:]):
        for j,op in enumerate(layer.integer_layer.ops):
            mod,dest=pairs[4*i+j]
            assert dest.data_ptr()!=mod.weight.data_ptr()
            if bits:
                q=base(op)
                x=rebuild(q,*encode(mod.weight,q,op.scale,bits))
            else:
                x=mod.weight
            dest.copy_(x)
            different+=(x!=mod.weight).sum().item()
    torch.cuda.synchronize()
    return different

def run(tau):
    torch.set_num_threads(8)
    data=json.loads(frozen.read_text())['datasets']
    import vllm
    from functools import partial
    from unittest.mock import patch
    with patch.object(vllm,"LLM",partial(vllm.LLM,enable_trace_replay=True)):
        llm=integrate.build('latched',1,tau,name='r7',async_mode=False)
    results={}
    for bits in (0,7,4):
        switched,=llm.collective_rpc(change,args=(bits,))
        print('bits',bits,'different',switched)
        assert bool(switched)==bool(bits)
        rows=[]
        for key in ('hellaswag','mbpp','math500'):
            for row in data[key][:16]:
                gold=row['ref_ids'][row.get('gold',0)]
                params=SamplingParams(temperature=0,seed=42,detokenize=False,logprobs=0,
                                      max_tokens=len(gold),trace_decode_token_ids=gold)
                llm.collective_rpc(install)
                try:
                    req,=llm.generate([dict(prompt_token_ids=row['input_ids'])],params,use_tqdm=False)
                finally:
                    steps,=llm.collective_rpc(finish)
                x,=req.outputs
                assert list(x.token_ids)==gold and len(steps)==len(gold)-1 and x.finish_reason=='length'
                depths=[d for d, in steps]
                assert all(1<=d<=16 and (tau<1 or d==16) for d in depths)
                nll=[-p[z].logprob for z,p in zip(gold,x.logprobs,strict=True)]
                assert all(math.isfinite(v) and v>=0 for v in nll)
                rows.append(dict(dataset=key,id=row['id'],prefill=nll[0],nll=nll[1:],depths=depths))
                if bits:
                    before=results[0][len(rows)-1]
                    assert before['id']==row['id'] and before['prefill']==nll[0]
            part=[v for r in rows if r['dataset']==key for v in r['nll']]
            print(key,len(part),math.exp(sum(part)/len(part)))
            results[bits]=rows
            (out/'result.json').write_text(json.dumps(results))

if __name__=='__main__':
    run(int(sys.argv[1])/100)
