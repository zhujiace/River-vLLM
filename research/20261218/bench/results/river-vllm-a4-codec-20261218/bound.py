"""vLLM V2 graph branch for 1..15 low rows, leaving decisions and other paths intact."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import torch
import compact12
import lean
import lean_ops
import speed
from native4 import Project

class Coded(lean_ops.SmallProject):
    def prepare(self):
        super().prepare()
        self.recipe=json.loads(Path(__file__).with_name('policy.json').read_text()).get(self.key)
        if self.recipe is not None:
            self.packed=compact12.prepare(self)
            print('lossless',self.key,self.recipe,self.packed.high.nbytes)

    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        if self.recipe is not None and not tail and getattr(plan,'small',False):
            return Project.__call__(self.packed,x,plan,gated=gated,out=out,config=(config[0],self.recipe))
        return super().__call__(x,plan,tail=tail,gated=gated,out=out,config=config)

if __name__=='__main__':
    with patch.object(lean_ops,'SmallProject',Coded):
        speed.build=lean.build
        speed.main('hetero',int(sys.argv[1]),.80,3)
