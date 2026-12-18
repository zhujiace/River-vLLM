"""Use tuned BF16 blocks for mixed steps only. The original tail and exit logic stay intact."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import integrate
import speed
from native4 import Project, load


class TunedProject(Project):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.choices=json.loads(Path(__file__).with_name('chosen.json').read_text())

    def __call__(self,x,plan=None,*,tail=False,gated=False,out=None,config=None):
        choice=self.choices[self.key]
        self.fn=load('a4' if tail else choice['lib'])
        if not tail and choice['code']:
            config=(config[0],choice['code'])
        return super().__call__(x,plan,tail=tail,gated=gated,out=out,config=config)


def build(*args,**kwargs):
    with patch.object(integrate,'Project',TunedProject):
        return integrate.build(*args,**kwargs)


if __name__=='__main__':
    speed.build=build
    speed.main('hetero',int(sys.argv[1]),.80,3)
