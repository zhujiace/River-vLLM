"""Individual projection graph times for queue simulation. W4A4 padded to a tile."""
import json
import torch
from micro import SHAPES, OUT, setup, measure
from native4 import Project
from pathlib import Path
from layout import stripe

def main():
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))
    torch.manual_seed(73)
    cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    table={}
    for k,n in SHAPES:
        x,w,q,s,bf,w4,_=setup(k,n,128)
        op=Project(w,q,s)
        for b in range(1,129):
            if b % 16 == 1: torch.cuda.empty_cache()
            key=f'{b}-{k}-{n}'
            c=1 if b<=16 else 64 if b<=80 else 128
            choice=cfg[f'{c}-{k}-{n}']['tail']
            def a4():
                return op(x[:b],tail=True,config=choice)
            table[key]=measure(dict(bf=lambda:bf(x[:b]),w4=lambda:w4(x[:b]),a4=a4), repeat=16)
        (OUT/'result.json').write_text(json.dumps(table,indent=1))
        print(k,n,table[key])
if __name__=='__main__':
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        main()
