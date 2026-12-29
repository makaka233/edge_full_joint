"""REBUILD187. From raw observations to a probability law over feasible prefixes."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from agents.reach178 import Reach

S, N, L = 22, 32, 104
STOP=S*N


def value(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32)


def relations(stages):
    a=np.flatnonzero(stages[1:,0]==stages[:-1,0])
    return a,a+1


def small(n,h,m):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,m),nn.Tanh())


def attributes(s):
    # A single executable across all hosts. Only per-stage work is
    # observable. Host-dependent execution factors are forbidden here.
    if np.ptp(s['factor'],axis=1).max()!=0:
        raise ValueError('host-specific software profile is not a stage attribute')
    st=s['stages']
    u=st[:,1:].copy()
    u[:,2]*=s['factor'][:,0]
    u/=[2,3,1,24,24,24,384]
    v=np.column_stack((s['nodes'],s['workers'],np.log1p(s['contract'])))/[20,32,512,12,np.log(31.)]
    return value(u),value(v)


def observation(s,prev,show_history):
    typ=s['stages'][:,0].astype(int)
    d=s['history'].transpose(2,1,0)[typ].copy()
    valid=np.broadcast_to(s['valid'],d.shape).copy()
    carry=s['carry'][:,:,[0,2]]
    past=np.zeros((S,N+L,4))
    if prev is not None:
        past[:,:N,0]=prev['od'].sum(1)
        past[:,N:,0]=np.einsum('sij,ije->se',prev['od'],s['routes'])
        past[:,:,1]=prev['served']
        past[:,:,2:]=prev['interference'].transpose(1,0,2)
    h=np.log1p(np.concatenate((carry,past),axis=-1))/10.
    if not show_history:
        d.fill(0)
        valid.fill(False)
        h.fill(0)
    raw=np.concatenate((d,valid,s['previous'][:,:,None],h[:,:N]),axis=2)
    wire=np.concatenate((h[:,N:],np.broadcast_to(s['links'][None,:,2:]/4000.,(S,L,1))),axis=2)
    return value(raw),value(wire),value(np.array(s['routes'],copy=True))


def distribution(logit,allowed,noise,pick):
    active=np.where(allowed,logit,-np.inf)
    chosen=int(np.argmax(active+noise)) if pick is None else pick
    if not allowed[chosen] or not np.isfinite(active[chosen]):
        raise ValueError('invalid support')
    v=active-active.max()
    z=np.exp(v)
    lp=v-np.log(z.sum())
    return chosen,lp[chosen],-np.dot(z[allowed]/z.sum(),lp[allowed])


class Actor(nn.Module):
    """All coefficients and directions of preference come from policy return."""
    def __init__(self,variant='graph',ablate='none'):
        super().__init__()
        if variant not in ('graph','pair') or ablate not in (
                'none','graph','uniform','prefix','history'):
            raise ValueError('unsupported policy')
        self.variant,self.ablate,self.temperature=variant,ablate,1.
        # Linear control can use actual per-stage work, node capacity, and
        # counts. It has no stage, service or site IDs and no graph features.
        self.linear=nn.Parameter(.01*torch.randn(7+5+4))
        if variant=='graph':
            self.stage=nn.Parameter(.02*torch.randn(S,8))
            self.site=nn.Parameter(.01*torch.randn(S,N))
            self.edge=small(7,12,4)
            self.entry=small(55+7+5+8+4,40,24)
            self.messages=small(4*24,40,24)
            self.head=nn.Linear(24,8)
            self.send=nn.Linear(24,8)
            self.receive=nn.Linear(24,8)
            self.route=nn.Linear(4,1,bias=False)
            for p in (self.head.weight,self.head.bias,self.send.weight,
                      self.send.bias,self.route.weight):
                nn.init.normal_(p,std=.01)

    def forward(self,s,prev):
        jobattr,hosts=attributes(s)
        w=self.linear
        loc=(hosts@torch.cat((w[7:11],w[15:16])))[None].expand(S,N)
        job=jobattr@w[:7]
        repeat=w[11].expand(S)
        density=w[12].expand(S,N)
        stop=w[13:14]
        extent=w[14:15]
        same=loc.new_zeros(S,S,N)
        road=loc.new_zeros(S,N,N)
        marginal,halt=torch.zeros_like(loc),torch.zeros_like(loc)
        if self.variant=='graph' and self.ablate not in ('uniform','graph'):
            raw,links,r=observation(s,prev,self.ablate!='history')
            edge=self.edge(links)
            end=torch.einsum('je,sed->sjd',r.mean(0),edge)
            u=self.entry(torch.cat((raw,jobattr[:,None,:].expand(-1,N,-1),
                hosts[None].expand(S,-1,-1),self.stage[:,None].expand(-1,N,-1),end),-1))
            a,b=relations(s['stages'])
            left,right=torch.zeros_like(u),torch.zeros_like(u)
            left[b],right[a]=u[a],u[b]
            v=self.messages(torch.cat((u,left,right,u.mean(0,keepdim=True).expand_as(u)),-1))
            p=self.head(v)
            loc=loc+self.site+p[:,:,0]
            job=job+p[:,:,1].mean(1)
            repeat=repeat+p[:,:,2].mean(1)
            density=density+p[:,:,3]
            stop=stop+p[:,:,4].mean()
            marginal,halt=p[:,:,6],p[:,:,7]
            same=torch.einsum('inh,jnh->ijn',self.receive(v),self.send(v))/8.**.5
            road=torch.einsum('ije,se->sij',r,self.route(edge).squeeze(-1))+torch.diag_embed(p[:,:,5])
        if self.ablate=='prefix':
            same,road,marginal,halt,density=(torch.zeros_like(z) for z in (same,road,marginal,halt,density))
        out=(loc,job,repeat,density,road,stop,same,marginal,halt,extent)
        if self.ablate=='uniform':
            out=tuple(torch.zeros_like(z) for z in out)
        return tuple(v.double() for v in out)

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, record=None, categorical_seed=None, cache_physical=False):
        loc, job, repeat, host, road, stop, coupling, marginal, halt, extent = (v.numpy() for v in self(s,prev))
        rng = np.random.default_rng(np.random.SeedSequence([
            int(seed), int(categorical_seed or 0), int(sign<0)]))
        noise = rng.gumbel(size=(STOP+1,S+1+N)) if record is None else None
        st = s['stages']
        masks = Reach(st, s['nodes'])
        x = np.zeros((S,N), dtype=bool)
        k = np.zeros(S)
        count = np.zeros(N)
        acts, choices, probs, entropies = [], [], [], []
        stage_masks, node_masks = [], []
        for t in range(STOP+1):
            allowed = masks.allowed(x)
            m = np.empty(S+1, bool)
            m[:-1] = allowed.any(1)
            m[-1] = k.min()>0
            if not m.any():
                raise ArithmeticError("non-extendible prefix")
            a = None if record is None else int(record['actions'][t])
            scores = np.empty(S+1)
            scores[:-1] = job+repeat*np.log1p(k)+(x*marginal).sum(1)/np.maximum(k,1.)
            scores[-1] = stop[0]+extent[0]*np.log1p(t)+(x*halt).sum()/max(1,t)
            # Conditional stage mass is one. STOP competes with CONTINUE,
            # independently of the number of still feasible stages.
            if m[-1] and m[:-1].any():
                scores[:-1] -= np.logaddexp.reduce(scores[:-1][m[:-1]])
            i, lp, entropy = distribution(scores, m, noise[t,:S+1] if a is None else 0.,
                                           None if a is None else a//N)
            stage_masks.append(m)
            choices.append(int(allowed.sum())+int(m[-1]))
            if i==S:
                probs.append(lp)
                entropies.append(entropy)
                acts.append(STOP)
                break
            logits = loc[i]+host[i]*np.log1p(count)+(coupling[i]*x).sum(0)/np.maximum(count,1.)
            if i and st[i-1,0]==st[i,0]:
                logits += (x[i-1]@road[i])/max(1.,k[i-1])
            if i<S-1 and st[i+1,0]==st[i,0]:
                logits += (road[i+1]@x[i+1])/max(1.,k[i+1])
            j, lq, h = distribution(logits, allowed[i], noise[t,S+1:] if a is None else 0.,
                                     None if a is None else a%N)
            probs.append(lp+lq)
            entropies.append(entropy+h)
            node_masks.append(allowed[i].copy())
            acts.append(i*N+j)
            x[i,j] = True
            k[i] += 1
            count[j] += 1
        if acts[-1]!=STOP or (record is not None and (not np.array_equal(record['x'],x)
                                or not np.array_equal(record['actions'],acts))):
            raise ArithmeticError("inconsistent sampled action")
        return dict(x=x.astype(np.uint8),actions=np.asarray(acts),logp=np.asarray(probs),
                    choices=np.asarray(choices),entropy=np.asarray(entropies),forced=choices[-1]==1,
                    z=np.empty(0),logz=0.,stage_masks=np.stack(stage_masks),node_masks=np.stack(node_masks))

    def score(self, s, prev, trace, *, laws=False):
        # Reconstruct the exact pre-action matrix at each draw. No future
        # placements, routing outcomes or work measurements enter the law.
        loc, job, repeat, host, road, stop, coupling, marginal, halt, extent = self(s,prev)
        actions = trace['actions']
        rows = torch.tensor(actions//N, dtype=torch.long)
        idx = torch.arange(len(rows)-1)
        i, j = rows[:-1], torch.tensor(actions[:-1]%N, dtype=torch.long)
        additions = loc.new_zeros(len(rows),S,N)
        additions[idx+1,i,j] = 1.
        x = additions.cumsum(0)
        total = torch.arange(len(rows),dtype=x.dtype).clamp(min=1.)
        k=x.sum(2)
        count=x[:-1].sum(1)
        ending = stop+extent*torch.arange(len(rows),dtype=x.dtype).log1p()+(x*halt).sum((1,2))/total
        stage = torch.cat((job+repeat*k.log1p()+(x*marginal).sum(2)/k.clamp_min(1.),ending[:,None]),1)
        stage = stage.masked_fill(~torch.as_tensor(trace['stage_masks']),-torch.inf)
        # A forced stop has no stage distribution. Zero its safe normalizer
        # before the final masked softmax so autograd never sees 0/0.
        has_stage = torch.as_tensor(trace['stage_masks'][:,:-1].any(1))
        stage_mass = stage[:,:-1].masked_fill(~has_stage[:,None],0.).logsumexp(1)
        stage = torch.cat((stage[:,:-1]-stage_mass[:,None],stage[:,-1:]),1)
        placement = loc[i]+host[i]*count.log1p()+(coupling[i]*x[:-1]).sum(1)/count.clamp_min(1.)
        a,b = relations(s['stages'])
        upstream = torch.zeros(S, dtype=torch.bool)
        following = torch.zeros(S, dtype=torch.bool)
        upstream[b], following[a] = True, True
        nxt = (i+1)%S
        placement = placement+torch.einsum('bi,bij->bj',x[idx,i-1],road[i])*upstream[i,None]/k[idx,i-1,None].clamp_min(1.)
        placement = placement+torch.einsum('bij,bj->bi',road[nxt],x[idx,nxt])*following[i,None]/k[idx,nxt,None].clamp_min(1.)
        placement = placement.masked_fill(~torch.as_tensor(trace['node_masks']),-torch.inf)
        ls,ln=stage.log_softmax(1),placement.log_softmax(1)
        law=ls[torch.arange(len(rows)),rows]
        node=ln[idx,j]
        joint=torch.cat((law[:-1]+node,law[-1:]))
        if laws:
            return joint,(ls.detach(),ln.detach())
        return joint


def load(path, ablate='none'):
    data = torch.load(Path(path), map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net = Actor(data['variant'], ablate)
    net.load_state_dict(data['net'])
    return net.eval()


