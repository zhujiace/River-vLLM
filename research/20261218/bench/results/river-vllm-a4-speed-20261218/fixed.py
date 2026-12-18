"""Paired counterfactual. Fixed 11 BF16 layers vs 16, matched River attention, no gates."""
import sys, json, os
from statistics import mean
from pathlib import Path
from unittest.mock import patch
import torch
from vllm.utils import torch_utils
from river_vllm import row_decode
from river_vllm.paged_gqa import decode_attention
from river_vllm.ifelse_bridge import conditional_capture
import speed,integrate

class Matched(row_decode.RowDecode):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.low=torch.zeros((),device=self.body.embed_tokens.weight.device,dtype=torch.bool)
    def forward(self,positions,ids,output,selected_depth):
        body=self.body
        with patch.object(torch_utils,'current_stream',return_value=torch.cuda.current_stream()), \
             decode_attention(body,len(ids)),conditional_capture(self.pool) as dispatch:
            hidden,res=body.embed_input_ids(ids),None
            for layer in body.layers[:11]:
                hidden,res=layer(positions,hidden,res)
            def suffix(low):
                x,r=hidden,res
                for layer in body.layers[11:]:
                    x,r=(layer._forward_quant if low else layer)(positions,x,r)
                output.copy_(body.norm(x,r)[0])
                selected_depth.fill_(11 if low else 16)
            handle=dispatch.new_handle()
            dispatch.set_handle(handle,self.low)
            dispatch.capture_if_else(handle,lambda:suffix(True),lambda:suffix(False))

@torch.inference_mode()
def switch(worker,low):
    worker.model_runner.river_decoder.low.fill_(low)
    torch.cuda.synchronize()

if __name__=='__main__':
    b=int(sys.argv[1])
    torch.set_num_threads(8)
    data,digest=speed.schedule(b)
    with patch.object(row_decode,'RowDecode',Matched):
        llm=integrate.build('hetero',b,.8)
    for flag in (False,True):
        llm.collective_rpc(switch,args=(flag,))
        for rows in data['warmup']:
            speed.archive.generate(llm,rows,32)
    result=dict(sha256=digest,b=b,rounds=[],audit=[])
    folder=Path(os.environ['RIVER_CASE_DIR'])
    for r in range(3):
        records=[]
        for i,rows in enumerate(data['timing']):
            rec={}
            for low in ([True,False] if (r+i)%2 else [False,True]):
                llm.collective_rpc(switch,args=(low,))
                if r==2:
                    llm.collective_rpc(speed.observe,args=('latched',))
                out=speed.archive.generate(llm,rows,128)
                key='fixed11' if low else 'fixed16'
                rec[key]=out
                if r:
                    ids=lambda o:[x['token_ids'] for x in o['requests']]
                    assert ids(out)==ids(result['rounds'][0][i][key])
                if r==2:
                    (phases,steps),=llm.collective_rpc(speed.fetch)
                    assert phases==[(b,b,sum(len(x['input_ids']) for x in rows))]+[(0,b,b)]*127
                    assert len(steps)==127 and all(cap==b and d==[11 if low else 16] for cap,d in steps)
                    result['audit'].append(dict(depth=11 if low else 16,batch=i,steps=len(steps)))
                print(r,i,key,mean(x['decode_s'] for x in out['requests'])*1000/127)
            records.append(rec)
        if r<2:result['rounds'].append(records)
        (folder/'result.json').write_text(json.dumps(result))
