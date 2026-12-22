"""Joint, trainable Agent-D. No environment rollout or archived model lookup."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from agents.deployment.hierarchy import decision
from training.placement_flow_net import FlowNet
from training.placement_direct import ORDER, options, check, packed


class Initial(nn.Module):
    """Five hierarchical coverage decisions, with seven trainable parameters."""
    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(.01*torch.randn(5,dtype=torch.double))
        self.log_odds = nn.Parameter(.01*torch.randn((),dtype=torch.double))
        self.spread = nn.Parameter(.01*torch.randn((),dtype=torch.double))

    def encode(self,ctx):
        return None

    def forward(self,ctx,active,width):
        u = self.log_scale[5-(width.bit_length()-1)].expand(22,32).clamp(-5,5)
        if width==32:
            return torch.stack((u,u+self.spread)),torch.stack((0*self.log_odds,self.log_odds))
        return torch.stack((u,u)),u.new_zeros(2)


@dataclass
class Frame:
    caps: tuple
    cpu: np.ndarray
    work: np.ndarray
    signals: np.ndarray

    @classmethod
    def read(cls,obs,valid,frame):
        if not 0<=valid<=24 or obs.shape!=(13160,) or frame.shape!=(157,):
            raise ValueError("invalid Agent-D observation")
        # Newest bin first. No padded bins or hidden current-period demand.
        hist = np.zeros((8,32,5))
        if valid:
            for start,col in ((0,0),(7016,2)):
                v = obs[start:start+6144].reshape(24,32,8)[:valid]
                hist[:,:,col] = np.log1p(v.mean(0).T)
                hist[:,:,col+1] = np.log1p(v[:min(4,valid)].mean(0).T)
            hist[:,:,4] = valid/24
        old = obs[6144:6848].reshape(22,32) if valid else np.zeros((22,32))
        idx = [0,2,5,8,11,14,17,20]
        copies = np.add.reduceat(old,idx,axis=0)/np.array([2,3,3,3,3,3,3,2])[:,None]
        load = np.log1p(np.maximum(0,obs[6848:6912].reshape(2,32).T))
        link = np.log1p(np.maximum(0,obs[6912:7016]))
        features = np.concatenate((hist,copies[...,None],np.broadcast_to(load,(8,32,2))),2)
        assert np.isfinite(features).all() and np.isfinite(link).all() and np.isfinite(frame).all()
        caps = tuple(map(tuple,frame[32:96].astype(np.int64).reshape(2,32).T))
        return cls(caps,frame[:32].copy(),frame[112:156].reshape(2,22).T/[1,100],
                   np.r_[features.ravel(),link])


def state_batch(model,states):
    cpu = torch.tensor(np.stack([v.cpu for v in states]),dtype=torch.float32)
    work = torch.tensor(np.stack([v.work for v in states]),dtype=torch.float32)
    inputs = torch.tensor(np.stack([v.signals for v in states]),dtype=torch.float32)
    # Mean outstanding transmission time along paths starting at this access node.
    link = inputs[:,2048:]@model.flow.path.T
    backlog = link.reshape(len(states),32,32).mean(2)[:,None,:,None].expand(-1,8,-1,-1)
    return cpu,work,torch.cat((inputs[:,:2048].view(-1,8,32,8),backlog),3)


@dataclass
class Action:
    action: np.ndarray
    logp: float
    trace: dict


@dataclass
class Tape:
    states: list
    bases: list
    initial_lp: np.ndarray
    steps: list


class JointAgent(nn.Module):
    """One initial sample and one trajectory of legal joint allocations per call."""
    def __init__(self,cat,routes,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.initial = Initial()
        self.flow = FlowNet(cat,routes,seed+31).float()
        self.history = nn.Sequential(nn.Linear(9,16),nn.Tanh(),nn.Linear(16,1,bias=False)).float()
        # Break the zero readout symmetry so the first batch can train attention.
        with torch.no_grad():
            self.flow.head.weight.normal_(0,.002)
            self.history[-1].weight.normal_(0,.01)
        self.readout = nn.Parameter(.002*torch.randn(96,dtype=torch.double))
        projection = np.random.default_rng(145).normal(size=(32,64))/np.sqrt(32)
        self.register_buffer("project",torch.from_numpy(projection))

    @torch.no_grad()
    def inherit(self,path):
        # Only the explicit comparison arm calls this. Never restore optimizer state.
        with np.load(path,allow_pickle=False) as src:
            values = dict(self.named_parameters())
            expected = {k for k in values if not k.startswith("history.")}
            if set(src.files)!=expected:
                raise ValueError("incomplete comparison weights")
            for name in expected:
                x = torch.from_numpy(src[name])
                assert x.shape==values[name].shape and torch.isfinite(x).all()
                values[name].copy_(x)

    def encode(self,x,cpu,work,h):
        delta = self.history(h).squeeze(-1)*h[:,:,:,4].gt(0)
        score,rate,load,shared,extra = functional_call(
            self.flow,{"entry":self.flow.entry+delta},(x,cpu,work))
        pools = []
        for sl in (slice(32),slice(32,None)):
            a = load[:,sl]
            for v in (a,a.square(),a.pow(3),shared[:,sl],extra[:,sl]):
                pools.extend((v.sum(1),v.amax(1)))
        counts = x.sum(2).float()
        peak = rate.amax(2)
        pressure = (rate*work[:,:,:1]/cpu[:,None,:]).amax(2)
        pools.extend([counts.sum(1),*((counts==i).float().sum(1) for i in range(1,6)),
                      peak.sum(1)/15,peak.amax(1)/15,pressure.sum(1),pressure.amax(1)])
        return torch.stack([score,*pools],1).double()

    def logits(self,enc,sizes,quantity):
        starts = np.cumsum(sizes)-sizes
        membership = torch.from_numpy(np.repeat(np.arange(len(sizes)),sizes))
        ref = enc[starts][membership]
        best = torch.stack([s.amax() for s in enc[:,0].split(sizes)])[membership]
        base = 12*torch.tanh((enc[:,0]-best)/12)
        changed = enc.new_ones(len(enc),2)
        changed[starts] = 0
        changed[:,int(quantity)] = 0
        phi = torch.cat((enc[:,1:]-ref[:,1:],changed),1)
        score = base+torch.cat((phi,torch.tanh(phi@self.project)),1)@self.readout
        return torch.cat([z.log_softmax(0) for z in score.split(sizes)])

    def block(self,batch,graphs,ids,sizes,quantity):
        # The step's legal support depends only on the realized prefix and caps.
        index = np.repeat(ids,sizes)
        chunks = []
        for start in range(0,len(graphs),128):
            sl = slice(start,start+128)
            chunks.append(self.encode(torch.from_numpy(graphs[sl]).bool(),
                                      *(v[index[sl]] for v in batch)))
        lp = self.logits(torch.cat(chunks),sizes,quantity)
        if not torch.isfinite(lp).all():
            raise ArithmeticError("invalid conditional probabilities")
        return lp

    @torch.no_grad()
    def draw(self,states,keys,record=False):
        if len(states)!=len(keys) or not states:
            raise ValueError("one independent random stream required per input")
        batch = state_batch(self,states)
        bases,initial_lp,actions,order,coins = [],[],[],[],[]
        for state,key in zip(states,keys):
            rng = np.random.default_rng(key)
            x,lp,_ = decision(self.initial,None,state.caps,rng)
            bases.append(x)
            initial_lp.append(float(lp))
            # Identical, policy-independent visiting plans and coins for paired versions.
            fixed = np.random.default_rng([146,*key,1])
            ring = fixed.permutation(32).tolist()
            pairs = []
            for _ in range(5):
                pairs.extend(tuple(sorted((ring[j],ring[31-j]))) for j in range(16))
                ring = [ring[0],ring[-1],*ring[1:-1]]
            order.append((pairs,fixed.permutation(32)))
            coins.append(fixed.random(len(ORDER)))
            actions.append(Action(x,float(lp),dict(base=packed(x),initial=float(lp),
                                                   choices=[],scores=0,entropy=[0.,0.],free=[0,0])))
        steps = []
        for t,(kind,k) in enumerate(ORDER):
            q = kind=="count"
            blocks,ids = [],[]
            for i,a in enumerate(actions):
                y = options(a.action,np.asarray(states[i].caps),order[i][int(q)][k])
                a.trace["choices"].append(0)
                if len(y)>1:
                    blocks.append(y)
                    ids.append(i)
            if not ids:
                continue
            sizes = [len(b) for b in blocks]
            graphs = np.concatenate(blocks)
            law = self.block(batch,graphs,ids,sizes,q).numpy()
            picks = []
            lo = 0
            for i,n in zip(ids,sizes):
                vals = law[lo:lo+n]
                p = np.exp(vals)
                cdf = p.cumsum()
                assert abs(cdf[-1]-1)<1e-11 and (p>0).all()
                j = int(np.searchsorted(cdf/cdf[-1],coins[i][t],side="right"))
                a = actions[i]
                a.action = graphs[lo+j].copy()
                a.logp += float(vals[j])
                a.trace["choices"][-1] = j
                a.trace["scores"] += n
                a.trace["free"][int(q)] += 1
                a.trace["entropy"][int(q)] += float(-(p@vals)/np.log(n))
                picks.append(lo+j)
                lo += n
            if record:
                steps.append((graphs,ids,sizes,q,picks,law))
        for a,state in zip(actions,states):
            assert np.isfinite(a.logp) and a.logp<=1.e-9
            check(a.action,a.action,np.asarray(state.caps))
        return actions,Tape(states,bases,np.array(initial_lp),steps) if record else None

    def act(self,obs,valid,frame,key):
        return self.draw([Frame.read(obs,valid,frame)],[key])[0][0]

    def replay(self,tape,adv=None):
        """Recompute log probabilities on the actually sampled prefixes, chunk by step."""
        current = torch.stack([decision(self.initial,None,s.caps,action=x)[1]
                               for s,x in zip(tape.states,tape.bases)])
        change = current.detach().numpy()-tape.initial_lp
        err = float(np.max(np.abs(change)))
        if adv is not None:
            (-(current@adv)).backward()
        kl = 0.
        batch = state_batch(self,tape.states)
        for graphs,ids,sizes,q,picks,old in tape.steps:
            lp = self.block(batch,graphs,ids,sizes,q)
            diff = old-lp.detach().numpy()
            err = max(err,float(np.max(np.abs(diff))))
            kl += float(np.exp(old)@diff)
            if adv is not None:
                (-(lp[picks]@adv[ids])).backward()
        if not np.isfinite(kl) or kl < -1e-8 or (adv is not None and err>1e-7):
            raise ArithmeticError("conditional replay mismatch")
        return max(kl,0.),float(change@change),err
