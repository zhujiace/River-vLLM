"""Check native and delayed 0.80 natural stops outside all timed work."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from vllm import SamplingParams
from river_vllm import row_decode
from delay import Delayed
from integrate import build

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.with_name('river-v2-intrabatch-20261126')))
from quality import load_inputs,sampling_options,spec_hash,generate_group,validate_group,save_new

if __name__=='__main__':
    name,b=sys.argv[1],int(sys.argv[2])
    torch.set_num_threads(8)
    folder=Path(os.environ['RIVER_CASE_DIR'])
    rows=load_inputs(128)
    assert b in (64,128) and name in ('delay','native')
    spec=dict(name=name,b=b,threshold=.8,sampling=sampling_options(),prompts=[r['prompt_sha256'] for r in rows],
              hashes=sha256((folder/'source.sha256').read_bytes()).hexdigest())
    save_new(folder/'metadata.json',spec)
    cls=Delayed if name=='delay' else row_decode.RowDecode
    with patch.object(row_decode,'RowDecode',cls):
        llm=build('hetero',b,.8,async_mode=False)
    params=SamplingParams(**sampling_options())
    for i in range(len(rows)//b):
        batch=rows[i*b:(i+1)*b]
        rec=generate_group(llm,params,batch,spec_hash(spec),i)
        validate_group(rec,spec_hash(spec),i,batch)
        save_new(folder/f'group-{i:03}.json',rec)
        print(name,b,i,len(rec['steps']),sum(len(r['token_ids']) for r in rec['requests']))
