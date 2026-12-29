"""REBUILD182. Current-prefix route attention, directed loads and conditional site scores.

All inference features are functions of observations and choices already sampled.
The dispatch and demand parameters are held fixed while estimating the policy gradient.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.policy178 import logsoftmax
from agents.policy180 import features, tensor, block, D, S, N, SIGMA
from agents.reach178 import Reach

FIRST = [0,2,5,8,11,14,17,20]
MARGINS = ('compute', 'wire', 'compute_energy', 'wire_energy', 'cpu_peak',
           'wire_peak', 'incoming_fraction', 'outgoing_match')


class Traffic(nn.Module):
    """Stage-specific attention over the entire origin by destination graph."""
    def __init__(self):
        super().__init__()
        self.forecast = block(52,32,1)
        self.edges = block(11,24,1)
        self.linear = nn.Linear(11,1,bias=False)

    def forward(self, s, f):
        st, nd = f['st'],f['nd']
        h=tensor(s['history'].transpose(2,1,0))
        valid=tensor(s['valid']).expand_as(h)
        # Shared temporal estimator. Only the original 24 observed windows and
        # current catalog are exposed. Missing histories also occur at test time.
        typ=tensor(st[FIRST,3:5]/np.array([1.,100.]))[:,None,:].expand(8,N,2)
        v=torch.cat((h.log1p(),valid,typ,tensor(s['alpha'])[:,None,None].expand(8,N,1),
                     tensor(s['beta'])[:,None,None].expand(8,N,1)),dim=2)
        rate=F.softplus(self.forecast(v).squeeze(-1)) + 1.e-6
        t=f['travel'][None,:,:]*st[:,None,4:5]
        exec_s=st[:,3:4]*s['factor']/nd[:,0]
        z=f['resource']
        def dest(a): return np.broadcast_to(a[:,None,:],t.shape)
        def slot(a): return np.broadcast_to(a[:,None,None],t.shape)
        def pair(a): return np.broadcast_to(a,t.shape)
        # P3 sees the actual queues. This model sees pre-deployment statistics.
        edge=np.stack([t*20,dest(exec_s)*20,dest(s['factor']),
                       pair(nd[:,0]/24),dest(z[:,:N,5]),dest(z[:,:N,8]),
                       pair(f['residual_wire']),slot(st[:,4]/100),
                       slot(np.log1p(f['volume'])), np.log1p(f['od'])/10,
                       pair(np.eye(N))],-1)
        e=tensor(edge)
        logits=(self.linear(e)+self.edges(e)).squeeze(-1)
        # Identical numerical range for prediction and the assignment loss.
        # This floor concerns only dispatch estimates, never action support.
        return rate,(logits-logits.amax(-1,keepdim=True)).clamp_min(-60.)

    def loss(self,s,prev,x,y):
        rate, scores=self(s,features(s,prev))
        n=tensor(y['od'])
        actual=n[FIRST].sum(2)/7200
        # Poisson excess loss in requests/s. Counts include only this period.
        domain=rate-actual+actual*(actual.clamp_min(1.e-12).log()-rate.log())
        masked=scores.masked_fill(~torch.as_tensor(x,dtype=torch.bool)[:,None,:],-1.e20)
        assign=-(n*masked.log_softmax(-1)).sum()/n.sum().clamp_min(1.)
        return domain.mean(),assign


class Prefix:
    """Exact one-addition differences under a frozen conditional assignment model.

    An empty stage uses the normalized all-host marginal as an uncertainty
    prior. No such partial state is ever executed. The set likelihood changes
    anew after every selected host. CPU and wire arrays are offered loads.
    """
    def __init__(self,s,f,rate,logits):
        self.st=f['st']
        self.service=self.st[:,0].astype(int)
        self.first=np.array(FIRST)
        self.end=np.r_[self.first[1:],S]
        assert np.array_equal(np.flatnonzero(~f['pre']),self.first)
        self.cpu=self.st[:,3:4]*s['factor']/f['nd'][:,0]
        self.wire=f['edge_time']
        self.w=np.exp(np.clip(logits-logits.max(-1,keepdims=True),-60,0))
        self.norm=np.zeros((S,N))
        self.p=self.w/self.w.sum(-1,keepdims=True)
        self.rates=rate
        self.q=np.zeros((S,N))
        self.stage_cpu=np.zeros((S,N))
        self.stage_bw=np.zeros((S,104))
        self.edge=np.einsum('soj,oje->soe',self.p,self.wire)*self.st[:,4,None,None]
        for i in self.first:
            self.propagate(i)

    def propagate(self,i):
        service=self.service[i]
        q=(self.rates[service] if i==self.first[service] else self.q[i-1]@self.p[i-1])
        for k in range(i,self.end[service]):
            self.q[k]=q
            self.stage_bw[k]=q@self.edge[k]
            q=q@self.p[k]
            self.stage_cpu[k]=q*self.cpu[k]

    def put(self,i,j,x):
        self.norm[i]+=self.w[i,:,j]
        self.p[i]=self.w[i]*x[i]/self.norm[i,:,None]
        self.edge[i]=np.einsum('oj,oje->oe',self.p[i],self.wire)*self.st[i,4]
        self.propagate(i)

    def margins(self,i):
        # Each column j is the increment for a new site. Decrease the old
        # probabilities at each source in the exact same proportion.
        q=self.q[i]
        mass=self.w[i]/(self.w[i]+self.norm[i,:,None])*q[:,None]
        added=mass.sum(0)
        d=np.diag(added)-mass.T@self.p[i]
        cpu=d*self.cpu[i]
        net=(np.einsum('oj,oje->je',mass,self.wire)*self.st[i,4] - mass.T@self.edge[i])
        for k in range(i+1,self.end[self.service[i]]):
            net+=d@self.edge[k]
            d=d@self.p[k]
            cpu+=d*self.cpu[k]
        u=self.stage_cpu.sum(0)
        v=self.stage_bw.sum(0)
        n=max(q.sum(),1.e-6)
        follow=(self.p[i+1].diagonal()*self.st[i,5]/100
                if i+1<self.end[self.service[i]] else np.zeros(N))
        return np.arcsinh(np.stack([cpu.sum(1)*20/n,net.sum(1)*20/n,
                                    ((2*u+cpu)*cpu).sum(1),((2*v+net)*net).sum(1),
                                    (u+cpu).max(1)-u.max(),(v+net).max(1)-v.max(),
                                    added/n,follow],1))


class Actor(nn.Module):
    def __init__(self, variant='graph',ablate='none'):
        super().__init__()
        if variant not in ('graph','shared','aware') or ablate not in ('none','base','history'):
            raise ValueError('policy variant')
        self.variant=variant
        self.ablate=ablate
        self.register_buffer('temperature',torch.tensor(1.,dtype=torch.float64))
        self.base=nn.Parameter(torch.randn(D)*.015)
        if variant=='graph':
            self.traffic=Traffic()
            self.marginal=nn.Parameter(torch.randn(len(MARGINS))*.015)
            self.identity=nn.Parameter(torch.randn(S,N)*.002)
            self.node=block(74+10+6,32,16)
            self.head=block(16*3,24,2)
            nn.init.normal_(self.head[-1].weight,std=.01)
            nn.init.zeros_(self.head[-1].bias)

    def set_temperature(self,t):
        if not math.isfinite(t) or t<=0:
            raise ValueError('temperature')
        self.temperature.fill_(t)

    @property
    def active(self):
        return self.variant=='graph' and self.ablate!='base'

    def local(self,s,f):
        # Current geometry, actor-specific preferences and competition at each
        # node. Previous resource observations enter as data, never as labels.
        st=f['st']
        nd=f['nd']
        a=s['factor']
        time=st[:,3:4]*a/nd[:,0]
        attrs=np.stack([a,time*20,nd[None,:,0]/(a*48),
                        (nd[None,:,1]-st[:,6:7])/24,(nd[None,:,2]-st[:,7:8])/384,
                        np.where(f['post'][:,None],np.roll(time,-1,axis=0)*20,0.)],2)
        u=self.node(tensor(np.concatenate([f['raw'],f['resource'][:,:N],attrs],-1)))
        h=self.head(torch.cat([u,u.mean(0,keepdim=True).expand_as(u),
                               u.mean(1,keepdim=True).expand_as(u)],2))
        return h[:,:,0]+self.identity,h[:,:,1].mean(1)

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, record=None, *, categorical_seed=None, cache_physical=False):
        if self.ablate=='history':
            s=dict(s, history=np.zeros_like(s['history']),valid=np.zeros_like(s['valid']))
        f = features(s, prev)
        mu=self.base.double().numpy()
        dg=np.zeros(len(MARGINS))
        if self.active:
            sites,jobs=(v.double().numpy() for v in self.local(s,f))
            rate,logits=self.traffic(s,f)
            graph=Prefix(s,f,rate.double().numpy(),logits.double().numpy())
            slopes=self.marginal.double().numpy()
        else:
            sites,jobs=np.zeros((S,N)),np.zeros(S)
        t = float(self.temperature)
        sigma = SIGMA*t
        rng = np.random.default_rng(int(seed))
        z = (mu + sign*sigma*rng.standard_normal(D) if record is None
             else np.asarray(record['z']))
        if categorical_seed is not None:
            rng = np.random.default_rng(int(categorical_seed))
        logz = float(-.5*np.square((z-mu)/sigma).sum()-D*math.log(sigma*math.sqrt(2*math.pi)))
        st, nd, travel = f['st'], f['nd'], f['travel']
        cpu = nd[:, 0]
        freq = f['volume']
        demand = freq*st[:, 3]
        inp, out = st[:, 4:5], st[:, 5:6]
        factor=s['factor']
        efficiency=cpu/factor
        exec_time = travel[None]*inp[:, :, None] + st[:, 3:4, None]*factor[:,None,:]/cpu
        origin = np.where((freq > 0)[:, None], f['weights'], 1./N)
        space = Reach(st, nd)
        x = np.zeros((S, N), np.uint8)
        size = np.zeros(S)
        capacity = np.zeros(S)
        required = np.zeros((S, N, 104), bool)
        overlap = np.zeros((S, N, N))
        gain = np.zeros_like(overlap)
        gain_exec = np.zeros_like(overlap)
        best_in = np.zeros((S, N))
        best_out = np.zeros_like(best_in)
        best_exec = np.zeros_like(best_in)
        basic = (jobs + z[5]*demand/24 + z[6]*freq*st[:, 4]/2000 +
                 z[7]*st[:, 6]/24 + z[8]*st[:, 7]/384)
        # Matched 26-parameter control also observes accelerator speed.
        speed=cpu/24 if self.variant=='aware' else efficiency/48
        static = sites + z[9]*speed + z[11]*travel.mean(0)*2000 + z[20]*f['old']
        actions, logp, entropy, choices = [], [], [], []
        ds, dj = np.zeros_like(sites), np.zeros_like(jobs)
        for k in range(S*N+1):
            mask = space.allowed(x)
            valid = mask.sum(1)
            stop = bool(np.all(size > 0))
            choices.append(int(valid.sum()) + int(stop))
            stage = (basic + z[0]*size + z[1]*np.log1p(size) + z[2]*capacity/24 +
                     z[3]*demand/(24+capacity) + z[4]*(size == 0) + z[21]*np.log1p(valid))
            sl = np.full(S+1, -np.inf)
            count = np.count_nonzero(valid)
            if count:
                cond = logsoftmax(np.where(valid, stage/t, -np.inf))
                sl[:S] = cond + math.log(count)
            if stop:
                sl[S] = z[22]/t
            if not count and not stop:
                raise RuntimeError('infeasible input')
            ls = logsoftmax(sl)
            i = (int((ls+rng.gumbel(size=S+1)).argmax()) if record is None
                 else int(record['actions'][k])//N)
            finite = np.isfinite(ls)
            ent = -np.dot(np.exp(ls[finite]), ls[finite])
            if i == S:
                if not stop:
                    raise ValueError('illegal stop')
                actions.append(S*N)
                logp.append(ls[S])
                entropy.append(ent)
                break
            if not 0 <= i < S or not valid[i]:
                raise ValueError('illegal stage')
            dj -= np.exp(cond)
            dj[i] += 1
            # Only the sampled stage needs a conditional location distribution.
            pos = x / np.maximum(1., size[:, None])
            src = pos[i-1] if f['pre'][i] else np.zeros(N)
            dst = pos[i+1] if f['post'][i] else np.zeros(N)
            source = src if src.any() else origin[i]
            near_in = best_out[i-1] if f['pre'][i] else np.zeros(N)
            near_out = best_in[i+1] if f['post'][i] else np.zeros(N)
            successor = best_exec[i+1] if f['post'][i] else np.zeros(N)
            load = (demand @ (pos*factor)) / cpu
            # Uniform dispatch is a feature only. The actual scheduler is unchanged.
            add = demand[i]/((size[i]+1)*efficiency[i])
            incremental = 2*load*add + add*add
            cross = source @ overlap[i]
            improve = source @ gain[i]
            loc = (static[i] + z[10]*load + z[12]*x.sum(0)/3 +
                   (z[13]*improve + z[14]*(src@travel) + z[16]*cross + z[18]*near_in)*inp[i]*20 +
                   (z[15]*(dst@travel.T) + z[19]*near_out)*out[i]*20 +
                   z[17]*(pos[i]@travel)*1000 + z[23]*incremental +
                   z[24]*successor*20 + z[25]*(source@gain_exec[i])*20)
            if self.active:
                margins=graph.margins(i)
                loc+=margins@slopes
            ll = logsoftmax(np.where(mask[i], loc/t, -np.inf))
            j = (int((ll+rng.gumbel(size=N)).argmax()) if record is None
                 else int(record['actions'][k])%N)
            if not mask[i, j]:
                raise ValueError('illegal host')
            diff = -np.exp(ll)
            diff[j] += 1
            ds[i] += diff
            if self.active:
                dg += diff@margins
            actions.append(i*N+j)
            logp.append(ls[i]+ll[j])
            entropy.append(ent-np.dot(np.exp(ll[mask[i]]), ll[mask[i]]))
            x[i, j] = 1
            if self.active:
                graph.put(i,j,x)
            if not size[i]:
                required[i] = f['r'][:, j].astype(bool)
                best_in[i], best_out[i] = travel[:, j], travel[j]
                best_exec[i] = exec_time[i, :, j]
            else:
                required[i] &= f['r'][:, j].astype(bool)
                best_in[i] = np.minimum(best_in[i], travel[:, j])
                best_out[i] = np.minimum(best_out[i], travel[j])
                best_exec[i] = np.minimum(best_exec[i], exec_time[i, :, j])
            overlap[i] = np.einsum('oe,oje->oj', required[i], f['edge_time'])
            gain[i] = np.maximum(0., best_in[i, :, None]-travel)
            gain_exec[i] = np.maximum(0., best_exec[i, :, None]-exec_time[i])
            size[i] += 1
            capacity[i] += cpu[j]
        if not actions or actions[-1] != S*N or not np.isfinite(logp).all() or not math.isfinite(logz):
            raise RuntimeError('invalid probability')
        if record is not None and (not np.array_equal(record['x'], x) or
                                   not np.array_equal(record['actions'], actions)):
            raise RuntimeError('replay differs')
        return dict(x=x, z=z, logz=logz, logp=np.asarray(logp), actions=np.asarray(actions),
                    choices=np.asarray(choices), forced=(choices[-1] == 1),
                    entropy=np.asarray(entropy), dz=(z-mu)/sigma**2, ds=ds/t, dj=dj/t, dg=dg/t)

    def score(self,s,prev,b):
        v=(self.base*tensor(b['dz'])).sum()
        if self.active:
            sites,jobs=self.local(s,features(s,prev))
            v=v+(sites*tensor(b['ds'])).sum()+(jobs*tensor(b['dj'])).sum()
            v=v+(self.marginal*tensor(b['dg'])).sum()
        return v


def load(path,ablate='none'):
    data=torch.load(Path(path),map_location='cpu',weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net=Actor(data['variant'],ablate=ablate)
    net.load_state_dict(data['net'])
    # Match collection flags. draw uses no_grad. No training updates in inference.
    return net.eval()
