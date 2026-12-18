"""One extra weight layout only if selected. No allocation during execution."""
import copy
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
        self.schedule=json.loads((root/'pick.json').read_text())
        self.striped=None

    def prepare(self):
        choices=self.schedule[self.key]
        if any(c['lib'] in ('stripe','few') for c in choices.values()):
            self.striped=copy.copy(self)
            stripe(self.striped)
            if all(c['lib'] in ('stripe','few') for c in choices.values()):
                self.high=self.striped.high # pure tails never dereference this pointer

    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        op=self
        lib='a4'
        if not tail:
            choice=self.schedule[self.key]['small' if getattr(plan,'small',False) else 'other']
            lib=choice['lib']
            if lib in ('stripe','few'):
                op=self.striped
            config=(config[0],choice['code'])
        op.fn=load(lib)
        return Project.__call__(op,x,plan,tail=tail,gated=gated,out=out,config=config)

class SmallLayer(integrate.Layer4):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for op in self.ops:op.prepare()

def build(*args,**kwargs):
    with patch.object(integrate,'Project',SmallProject),patch.object(integrate,'Layer4',SmallLayer):
        return integrate.build(*args,**kwargs)
