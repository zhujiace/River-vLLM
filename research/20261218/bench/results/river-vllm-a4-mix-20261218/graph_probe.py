import sys,json,torch
import integrate,speed
def install(worker):
    m=worker.model_runner.cudagraph_manager
    old=m.run_fullgraph
    step=0
    def run(desc):
        nonlocal step
        step+=1
        if step not in [7,23,47]:
            return old(desc)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        y=old(desc)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print('profiled',step,desc.num_tokens)
        return y
    m.run_fullgraph=run
torch.set_num_threads(8)
mode,b=sys.argv[1],int(sys.argv[2])
llm=(speed.build if mode=='bf16' else integrate.build)(mode,b,.8)
data,_=speed.schedule(b)
for rows in data['warmup']:
    speed.archive.generate(llm,rows,32)
llm.collective_rpc(install)
batch=speed.archive.generate(llm,data['timing'][0],64)
(speed.OUT/'result.json').write_text(json.dumps(batch))
