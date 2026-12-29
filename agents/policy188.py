"""REBUILD188. From raw observations to a probability law over feasible prefixes."""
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


def observe(s,prev,with_demand):
    # Keep valid-window flags even when testing sensitivity to demand levels.
    business=s['stages'][:,0].astype(int)
    d=s['history'].transpose(2,1,0)[business].copy()
    valid=np.broadcast_to(s['valid'],d.shape)
    if not with_demand:
        d.fill(0.)
    signals=np.zeros((S,N+L,4))
    if prev is not None:
        signals[:,:N,0]=prev['od'].sum(1)
        signals[:,N:,0]=np.einsum('sij,ije->se',prev['od'],s['routes'])
        signals[:,:,1]=prev['served']
        signals[:,:,2:]=prev['interference'].transpose(1,0,2)
    z=np.log1p(np.concatenate((s['carry'],signals),axis=-1))/10.
    loc=np.concatenate((z[:,:N],s['previous'][:,:,None]),axis=-1)
    wire=np.concatenate((z[:,N:],np.broadcast_to(s['links'][None,:,2:]/4000.,(S,L,1))),axis=-1)
    return (value(np.concatenate((np.log1p(d),valid),axis=-1)),value(loc),value(wire),
            value(s['routes'].copy()))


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
    """Random preferences with learned prefix messages over replicas and routes."""
    def __init__(self,variant='graph',ablate='none'):
        super().__init__()
        if variant not in ('graph','pair') or ablate not in (
                'none','graph','uniform','prefix','history'):
            raise ValueError('unsupported policy')
        self.variant,self.ablate,self.temperature=variant,ablate,1.
        self.linear=nn.Parameter(.01*torch.randn(16))
        if variant=='graph':
            self.stage=nn.Parameter(.02*torch.randn(S,8))
            self.site=nn.Parameter(.01*torch.randn(S,N))
            self.temporal=small(48,16,8)
            self.edge=small(9,12,4)
            self.source=nn.Linear(8,5)
            self.entry=small(8+9+7+5+8+4+8,48,24)
            self.message=small(24*4,48,24)
            self.head=nn.Linear(24,8,bias=False)
            self.emit=nn.Linear(24,8)
            self.query=nn.Linear(24,16,bias=False)
            self.route=nn.Linear(4,1,bias=False)
            for p in [self.head.weight,self.route.weight,self.query.weight]:
                nn.init.normal_(p,std=.015)

    def forward(self,s,prev):
        jobs,hosts=attributes(s)
        w=self.linear
        loc=(hosts@torch.cat((w[7:11],w[15:16])))[None].expand(S,N)
        job=jobs@w[:7]
        repeat=w[11].expand(S)
        density=w[12].expand(S,N)
        stop=w[13:14]
        extent=w[14:15]
        road=loc.new_zeros(S,N,N)
        emit=loc.new_zeros(S,N,8)
        read=group=emit
        marginal,halt=torch.zeros_like(loc),torch.zeros_like(loc)
        if self.variant=='graph' and self.ablate not in ('uniform','graph'):
            history,prior,links,r=observe(s,prev,self.ablate!='history')
            time=self.temporal(history)
            source=self.source(time)
            edge=self.edge(links)
            paths=torch.einsum('ije,sed->sijd',r,edge)
            # Demand from any AP, including remote ones, can change the
            # relative preference for hosts with different directed routes.
            alpha=source[:,:,:1].softmax(1)
            incoming=(paths*(alpha*(1.+source[:,:,1:].tanh()))[:,:,None,:]).sum(1)
            context=(time*alpha).sum(1,keepdim=True).expand_as(time)
            u=self.entry(torch.cat((time,prior,jobs[:,None,:].expand(-1,N,-1),
                hosts[None].expand(S,-1,-1),self.stage[:,None,:].expand(-1,N,-1),
                incoming,context),-1))
            a,b=relations(s['stages'])
            left,right=torch.zeros_like(u),torch.zeros_like(u)
            left[b],right[a]=u[a],u[b]
            v=self.message(torch.cat((u,left,right,u.mean(0,keepdim=True).expand_as(u)),-1))
            p=self.head(v)
            loc=loc+self.site+p[:,:,0]
            job=job+p[:,:,1].mean(1)
            repeat=repeat+p[:,:,2].mean(1)
            density=density+p[:,:,3]
            stop=stop+p[:,:,4].mean()
            marginal,halt=p[:,:,6],p[:,:,7]
            emit=self.emit(v).tanh()
            read,group=(self.query(v)/8.**.5).chunk(2,dim=2)
            road=self.route(paths).squeeze(-1)+torch.diag_embed(p[:,:,5])
        if self.ablate=='prefix':
            emit,road,marginal,halt,density=[torch.zeros_like(v) for v in (emit,road,marginal,halt,density)]
        out=(loc,job,repeat,density,road,stop,emit,read,group,marginal,halt,extent)
        if self.ablate=='uniform':
            out=tuple(torch.zeros_like(z) for z in out)
        return tuple(v.double() for v in out)

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, record=None, categorical_seed=None, cache_physical=False):
        loc, job, repeat, host, road, stop, emit, read, group, marginal, halt, extent = (v.numpy() for v in self(s,prev))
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
            mass=x/np.maximum(k[:,None],1.)
            pooled=np.tanh((mass[:,:,None]*emit).sum(0))
            scores[:-1] = job+repeat*np.log1p(k)+(mass*(marginal+(group*pooled).sum(-1))).sum(1)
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
            logits = loc[i]+host[i]*np.log1p(count)+(read[i]*pooled).sum(-1)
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
        loc, job, repeat, host, road, stop, emit, read, group, marginal, halt, extent = self(s,prev)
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
        mass=x/k.clamp_min(1.)[:,:,None]
        pooled=torch.einsum('tsj,sjd->tjd',mass,emit).tanh()
        value=marginal+torch.einsum('tjd,sjd->tsj',pooled,group)
        stage = torch.cat((job+repeat*k.log1p()+(mass*value).sum(2),ending[:,None]),1)
        stage = stage.masked_fill(~torch.as_tensor(trace['stage_masks']),-torch.inf)
        # A forced stop has no stage distribution. Zero its safe normalizer
        # before the final masked softmax so autograd never sees 0/0.
        has_stage = torch.as_tensor(trace['stage_masks'][:,:-1].any(1))
        stage_mass = stage[:,:-1].masked_fill(~has_stage[:,None],0.).logsumexp(1)
        stage = torch.cat((stage[:,:-1]-stage_mass[:,None],stage[:,-1:]),1)
        placement = loc[i]+host[i]*count.log1p()+(read[i]*pooled[:-1]).sum(-1)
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


