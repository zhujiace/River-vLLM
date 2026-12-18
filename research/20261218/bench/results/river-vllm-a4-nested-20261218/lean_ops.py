"""All-INT4 tails, small mixed paths and general mixed paths share a single layout."""
import json
from pathlib import Path
from unittest.mock import patch
import integrate
from layout import stripe
from native4 import Project, load

root=Path(__file__).parent

class SmallProject(Project):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.schedule=json.loads((root/'lean.json').read_text())

    def prepare(self):
        stripe(self)

    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        lib='tail'
        if not tail:
            group='small' if getattr(plan,'small',False) else 'late' if getattr(plan,'late',False) else 'other'
            choice=self.schedule[self.key][group]
            lib=choice['lib']
            assert lib in ('few','stripe','late') and choice['code']!=242
            config=(config[0],choice['code'])
        self.fn=load(lib)
        return super().__call__(x,plan,tail=tail,gated=gated,out=out,config=config)

class SmallLayer(integrate.Layer4):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for op in self.ops:op.prepare()

def build(*args,**kwargs):
    with patch.object(integrate,'Project',SmallProject),patch.object(integrate,'Layer4',SmallLayer):
        return integrate.build(*args,**kwargs)
