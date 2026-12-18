"""One isolated NCU probe of each launch, outside all timing runs."""
import json
import torch
from bench import setup,encoded,cases,OUT

with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
    torch.manual_seed(418)
    w,op,q=setup(7)
    enc={m:encoded(7,op,q,m) for m in [1,2,3,4,5]}
    records=[]
    for b,h in [(64,58),(128,116)]:
        fns=cases(b,h,w,op,enc,[414,1414,2414,3414,4414,5414])
        for name,fn in fns.items():
            for _ in range(5):fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            y=fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            records.append(dict(b=b,h=h,method=name))
            print(records[-1])
    (OUT/'result.json').write_text(json.dumps(records))
