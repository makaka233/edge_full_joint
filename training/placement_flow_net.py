"""REBUILD139. Masked GATv2 over service transitions, with shared resource aggregation."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def difference(x):
    return x[:,1:]-x[:,:1]


def probability(scores):
    # One score per graph. A and B have no learned role or reference bit.
    z = 12*torch.tanh(difference(scores.double())/12)
    p = z.sigmoid()
    with torch.no_grad():
        assert torch.isfinite(scores).all() and torch.all((p>0)&(p<1))
        torch.testing.assert_close(p,torch.stack([torch.zeros_like(z),z],-1).softmax(-1)[...,1])
        torch.testing.assert_close(p+(-z).sigmoid(),torch.ones_like(p),atol=1e-13,rtol=0)
    return z,p


class FlowNet(nn.Module):
    def __init__(self,cat,routes,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = [np.flatnonzero(cat.stages[:,1]==j).tolist() for j in range(3)]
        self.prev = [np.searchsorted(self.layers[j-1],np.array(self.layers[j])-1).tolist()
                     for j in (1,2)]
        self.order = np.argsort(sum(self.layers,[])).tolist()
        for j in (1,2):
            for i,k in zip(self.layers[j],self.prev[j-1]):
                assert self.layers[j-1][k]==i-1 and cat.stages[i,0]==cat.stages[i-1,0]
        self.register_buffer("path",torch.tensor(routes.reshape(1024,104),dtype=torch.get_default_dtype()))
        self.register_buffer("bw",torch.tensor(cat.links[:,2],dtype=torch.get_default_dtype()))
        self.register_buffer("seconds",self.path@(1/self.bw))
        self.entry = nn.Parameter(torch.zeros(8,32))
        self.edge = nn.Linear(7,8)
        self.attn = nn.Linear(8,1,bias=False)
        self.share = nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,2))
        self.head = nn.Linear(20,1,bias=False)
        nn.init.zeros_(self.head.weight)

    def edges(self,x,cpu,work):
        batch = len(x)
        groups = []
        # Padded destinations are excluded at softmax. Only active sources
        # transmit mass to the next layer. No measured traffic enters here.
        for depth,idx in enumerate(self.layers):
            mask = x[:,idx]
            k = int(mask.sum(-1).max())
            key = mask.int()*torch.arange(32,0,-1)
            vals,dst = key.topk(k,dim=-1)
            valid = vals>0
            if depth==0:
                src = torch.arange(32).expand(batch,8,32)
            else:
                src = groups[-1]["dst"][:,self.prev[depth-1]]
            path = src.unsqueeze(-1)*32+dst.unsqueeze(2)
            msg = work[:,idx,1]*100
            link = self.seconds[path]*msg[:,:,None,None]
            tc = work[:,idx,:1]/cpu.gather(1,dst.flatten(1)).view_as(dst)
            base = (link+tc.unsqueeze(2)).masked_fill(~valid.unsqueeze(2),float("inf"))
            if depth:
                groups[-1]["next"][:,self.prev[depth-1]] = base.amin(-1)
            groups.append(dict(dst=dst,path=path,tc=tc,valid=valid,link=link,msg=msg,
                               source=cpu.gather(1,src.flatten(1)).view_as(src),
                               next=torch.zeros_like(tc)))
        return groups

    def propagate(self,groups,cpu,work,last=None):
        batch = len(cpu)
        node = torch.zeros_like(cpu) if last is None else last[:,:32]
        delay = (None if last is None else (last[:,32:]/self.bw)@self.path.T)
        rates = (.48*torch.exp(2*torch.tanh(self.entry))).expand(batch,8,32)
        routed = cpu.new_zeros(batch,1024)
        received = []
        for depth,g in enumerate(groups):
            if depth:
                rates = rates[:,self.prev[depth-1]]
            dst,link,path = g["dst"],g["link"],g["path"]
            local = node.gather(1,dst.flatten(1)).view_as(dst)
            congestion = (torch.zeros_like(link) if delay is None else
                          delay.gather(1,path.flatten(1)).view_as(path)*g["msg"][:,:,None,None])
            # Linear transform of concatenated source, receiver and edge
            # features is the sum of three learned transforms before LeakyReLU.
            raw = torch.stack(torch.broadcast_tensors(
                g["source"].unsqueeze(-1)/30,g["tc"].unsqueeze(2)*30,
                g["next"].unsqueeze(2)*30,link*30,local.unsqueeze(2),
                congestion*30,rates.unsqueeze(-1)/15),-1)
            z = self.attn(F.leaky_relu(self.edge(raw),.2)).squeeze(-1)
            alpha = z.masked_fill(~g["valid"].unsqueeze(2),-torch.inf).softmax(-1)
            sent = rates.unsqueeze(-1)*alpha
            rates = sent.sum(2)
            received.append(rates.new_zeros(batch,len(self.layers[depth]),32).scatter_add(-1,dst,rates))
            mb = sent*g["msg"][:,:,None,None]
            routed = routed.scatter_add(1,path.flatten(1),mb.flatten(1))
        dispatch = torch.cat(received,1)[:,self.order]
        cpu_load = (dispatch*work[:,:,:1]).sum(1)/cpu
        load = torch.cat([cpu_load,(routed@self.path)/self.bw],1)
        return dispatch,load

    def forward(self,x,cpu,work):
        groups = self.edges(x,cpu,work)
        _,estimate = self.propagate(groups,cpu,work)
        rate,load = self.propagate(groups,cpu,work,estimate)
        kind = (torch.arange(136)<32).to(load).expand_as(load)
        features = torch.stack([load,load.square(),kind,kind*load],-1)
        y = self.share(features)
        shared = -torch.expm1(-load*F.softplus(y[:,:,0]))
        extra = load*F.softplus(y[:,:,1])
        # Shared-time fraction and log(1 + extra residence per second).
        # Identical readout and initialization in every arm.
        pools = []
        for sl in (slice(32),slice(32,None)):
            a = load[:,sl]
            for v in (a,a.square(),a.pow(3),shared[:,sl],extra[:,sl]):
                pools.extend((v.sum(1),v.amax(1)))
        score = self.head(torch.stack(pools,1)).squeeze(1)
        return score,rate,load,shared,extra


def error(output,target):
    diff = output-target
    return diff.square().mean()+difference(diff).square().mean()


def losses(pred,truth):
    score,rate,load,shared,extra = pred
    reward,dispatch,pressure,time,stay = truth
    z,p = probability(score)
    policy = -((p-.5)*difference(reward)).mean()
    flow = (error(rate,dispatch)+10*error(load[:,:,:32],pressure[:,:,:32])+
            50*error(load[:,:,32:],pressure[:,:,32:]))
    competition = 10*(error(shared,time)+error(extra,stay))
    return policy,flow,competition
