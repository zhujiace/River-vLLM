import torch,json,sys
from bench import OUT,K,setup,packed,runner,plan
torch.manual_seed(313)
with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
    w,op,codes=setup(7)
    rows=[]
    for batch,choices in json.loads(sys.argv[1]).items():
        b=int(batch)
        h=b-(6 if b==64 else 12)
        x=torch.randn(b,K,device='cuda',dtype=torch.bfloat16)
        p=plan(b,h)
        fns={'old':runner(op,x,p,'few',424)}
        for lib,code in choices:
            ref,new=packed(w,op,codes,code//1000,lib)
            alt=runner(new,x,p,lib,code)
            assert torch.equal(alt().view(torch.int16),runner(ref,x,p,'few',424)().view(torch.int16))
            fns[f'{lib}{code}']=alt
        for name,fn in fns.items():
            for _ in range(5):fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            y=fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            rows.append(dict(b=b,h=h,method=name))
            print(rows[-1])
    (OUT/'result.json').write_text(json.dumps(rows))
