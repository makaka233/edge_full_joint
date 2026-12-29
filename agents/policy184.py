"""Raw graph actor for multicore deployment, trained at constant temperature."""
from pathlib import Path
import torch
from torch import nn
from agents.policy183 import Actor as RawActor


class Actor(RawActor):
    def __init__(self,variant='graph',ablate='none'):
        super().__init__(variant,ablate)
        if variant!='pair':
            self.parallelism=nn.Parameter(torch.randn(1)*.01)

    def forward(self,s,prev):
        # The observation's total CPU is expressed in tens of Gcycles/s.
        # Keep worker count separate. Do not expose the synthetic speed table.
        nodes=s['nodes'].copy()
        nodes[:,0]/=10.
        inputs=dict(s,nodes=nodes,history=s['history']/10.)
        inputs.pop('factor',None)
        # Keep measured counts. Avoid exposing simulator-only service
        # reservations of queued or in-flight requests.
        inputs['carry']=s['carry'].copy()
        inputs['carry'][:,:,1::2]=0.
        loc,*other=super().forward(inputs,prev)
        if self.variant!='pair' and self.ablate not in ('uniform','graph'):
            m=torch.as_tensor(s['workers'],dtype=loc.dtype)
            loc=loc+self.parallelism*(m/10.)
        return (loc,*other)


def load(path,ablate='none'):
    data=torch.load(Path(path),map_location='cpu',weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net=Actor(data['variant'],ablate)
    net.load_state_dict(data['net'])
    return net.eval()
