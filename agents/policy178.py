"""REBUILD178 model-free set policy. No action repair or candidate generator."""
import math
import numpy as np
import torch
from torch import nn

from agents.reach178 import Reach

S,N = 22,32
STOP=S*N
# Each column is a shared physical coordinate. All signs and magnitudes are learned.
FIELDS=('multiplicity','multiplicity_log','capacity_sum','demand_per_host',
        'coverage_gap','compute_intensity','input_intensity','memory','storage',
        'capacity','remaining_ram','remaining_ssd','occupation','origin_distance',
        'previous_distance','following_distance','path_intersection','separation',
        'prior_cpu','prior_wire','previous_location','availability','stop')
D=len(FIELDS)
SIGMA=.45
ROUTE_FIELDS=(*FIELDS[:10],'placed_work','accessibility','occupation','coverage_delta',
              'previous_distance','following_distance','mandatory_wire','separation',
              'nearest_previous','nearest_following','previous_location','availability','stop')


def f32(a):
    return torch.as_tensor(a,dtype=torch.float32)


def logsoftmax(a):
    peak=np.max(a)
    return a-(peak+np.log(np.exp(a-peak).sum()))


def make_inputs(s, prev):
    st, nd, edge = (s[k] for k in ('stages','nodes','links'))
    r=s['routes'].astype(np.float64)
    hist=s['history'].transpose(2,1,0)[st[:,0].astype(int)]
    rate=hist.sum(-1)/max(1,s['valid'].sum())
    volume=rate.sum(1)
    types=st[:,0].astype(int)
    weights=rate/np.maximum(volume[:,None],1.e-8)
    travel=(r/edge[:,2]).sum(-1)
    cpu=nd[:,0]
    carry=s['carry']
    time=carry[:,:,1]+carry[:,:,3]
    shared=time.sum(0)/7200
    old=s['previous']
    if prev is None:
        od=np.zeros((S,N,N))
        dwell=np.zeros((S,136))
        service=np.zeros_like(dwell)
        busy=np.zeros(136)
        comp=np.zeros((S,136,2))
    else:
        od=prev['od']
        v=prev['boundary_dwell']
        dwell=np.c_[v[:704].reshape(S,N),v[704:2992].reshape(S,104)]
        service=prev['served']/7200
        busy=prev['feedback'][2992:3128]/7200
        comp=prev['interference'].transpose(1,0,2)
    # Real event memory is only from t-1. Each stage retains all directed edges.
    resource=np.concatenate([np.log1p(carry),np.log1p(dwell[:,:,None]),
        service[:,:,None],np.log1p(comp),
        np.broadcast_to(busy[None,:,None],(S,136,1)),
        np.broadcast_to(np.log1p(shared)[None,:,None],(S,136,1))],-1)
    pre=np.r_[False,types[1:]==types[:-1]]
    post=np.r_[types[1:]==types[:-1],False]
    def col(a):
        return np.broadcast_to(a[:,None],(S,N))
    def row(a):
        return np.broadcast_to(a[None,:],(S,N))
    a=np.stack([old, col(st[:,1]),col(st[:,2]),col(st[:,3]),col(st[:,4]/100),
        col(st[:,5]/100),col(st[:,6]/24),col(st[:,7]/384),row(cpu/24),
        row(nd[:,1]/24),row(nd[:,2]/384),col(s['alpha'][types]),col(s['beta'][types]),
        col(np.log1p(volume)), np.log1p(rate),weights,weights@travel*st[:,4:5]*10,
        np.log1p(od.sum(1)),np.log1p(od.sum(2)),np.log1p(time[:,:32]),
        col(st[:,3]*volume)/cpu, row(np.log1p(shared[:32])),
        np.log1p(dwell[:,:32]), np.log1p(weights@(r@shared[32:])),
        row(np.log1p(s['residual'][:32])),row(np.log1p(s['residual'][32:64]))],-1)
    raw=np.concatenate([np.log1p(hist),np.broadcast_to(s['valid'],hist.shape),a],-1)
    # Full route incidence, with exact physical link identities (no learned neighbor cutoff).
    return dict(raw=raw,resource=resource,r=r,volume=volume,travel=travel,st=st,nd=nd,
                pre=pre,post=post,weights=weights,shared=shared,old=old,
                od=od, wire=np.log1p(dwell[:,32:]), freq=rate)


def block(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


class Policy(nn.Module):
    def __init__(self,route=False):
        super().__init__()
        self.route=route
        if route:
            self.register_buffer('anneal',torch.tensor(0,dtype=torch.long))
        self.stage=nn.Parameter(torch.randn(S,8)*.06)
        self.host=nn.Parameter(torch.randn(N,8)*.06)
        self.individual=nn.Parameter(torch.randn(S,N)*.006)
        self.events=block(10,24,8)
        self.cells=block(74+16+16,48,32)
        self.state=block(32,32,D)
        self.position=block(32,24,1)
        self.job=block(32,24,1)
        self.base=nn.Parameter(torch.randn(D)*.015)
        for h in [self.position,self.job,self.state]:
            nn.init.normal_(h[-1].weight,std=.015)
            nn.init.zeros_(h[-1].bias)

    def forward(self,f):
        u=self.events(f32(f['resource']))
        routing=f32(f['r'])
        # Origin mixtures from measured demand and the complete last dispatch.
        sources=f32(f['od'].sum(2))
        sources=sources/sources.sum(1,keepdim=True).clamp_min(1)
        weights=f32(f['weights'])+sources
        reaches=weights@routing.reshape(N,-1)
        # For each destination, aggregate stage-specific edge history over possible paths.
        incoming=torch.bmm(reaches.reshape(S,N,104),u[:,32:])
        raw=torch.cat((f32(f['raw']),self.stage[:,None].expand(S,N,8),
                       self.host[None].expand(S,N,8),u[:,:32],incoming),-1)
        c=self.cells(raw)
        return (self.base+self.state(c.mean((0,1))),
                self.position(c).squeeze(-1)+self.individual,
                self.job(c.mean(1)).squeeze(-1))

    @torch.no_grad()
    def draw(self,s,seed,prev=None,sign=1,record=None):
        f=make_inputs(s,prev)
        mu,sites,jobs=[a.double().numpy() for a in self(f)]
        rng=np.random.default_rng(int(seed))
        noise=sign*rng.standard_normal(D)
        t=1.-.8*min(int(self.anneal)/72.,1.) if self.route else 1.
        sigma=SIGMA*t
        z=mu+sigma*noise if record is None else np.asarray(record['z'])
        logz=float(-.5*np.square((z-mu)/sigma).sum()-D*math.log(sigma*math.sqrt(2*math.pi)))
        x=np.zeros((S,N),np.uint8)
        space=Reach(s['stages'],s['nodes'])
        st,nd,travel=f['st'],f['nd'],f['travel']
        remaining=nd[:,1:].copy()
        freq=f['volume']
        demand=freq*st[:,3]
        price=freq*st[:,4]/2000
        cpu=nd[:,0]
        # All coefficients are drawn from the policy. No designated hosts/counts.
        basic=(jobs+z[5]*demand/24+z[6]*price+z[7]*st[:,6]/24+z[8]*st[:,7]/384)
        if self.route:
            # No-load travel time per Mbit, before any request is assigned.
            sites=sites+z[9]*cpu/24+z[11]*travel.mean(0)*2000+z[20]*f['old']
            best_in=np.zeros((S,N))
            best_out=np.zeros((S,N))
            gain=np.zeros((S,N,N))
            edge_time=f['r']/s['links'][:,2]
            origin=np.where((freq>0)[:,None],f['weights'],1./N)
        else:
            sites=(sites+z[9]*cpu/24+z[13]*(f['weights']@travel)*st[:,4:5]*10+
                   z[18]*np.log1p(f['shared'][:32])+z[19]*np.log1p(f['weights']@(f['r']@f['shared'][32:]))+
                   z[20]*f['old'])
        amount=np.zeros(S)
        capacity=np.zeros(S)
        # overlap[i,o,j] is the number of hops o->j shared with every selected host.
        # Update by intersection on selection, not by a model of future traffic.
        required=np.zeros((S,N,104),bool)
        overlap=np.zeros((S,N,N))
        actions,lp,entries,entropy=[],[],[],[]
        grad_sites=np.zeros_like(sites)
        grad_jobs=np.zeros_like(jobs)
        for k in range(STOP+1):
            mask=space.allowed(x)
            valid=mask.sum(1)
            can_end=bool(np.all(amount>0))
            norm=np.maximum(amount[:,None],1.)
            pos=x/norm
            src=np.roll(pos,1,0)*f['pre'][:,None]
            dst=np.roll(pos,-1,0)*f['post'][:,None]
            inbound=src@travel
            outbound=dst@travel.T
            current=pos@travel
            ratios=remaining/nd[:,1:]
            cross=(src[:,:,None]*overlap).sum(1)
            marginal=(basic+z[0]*amount+z[1]*np.log1p(amount)+z[2]*capacity/24+
                      z[3]*demand/(24+capacity)+z[4]*(amount==0)+
                      z[21]*np.log1p(valid))
            if self.route:
                # For unknown predecessor locations keep the all-origin view.
                # Persistent links belong to every path to this stage's current set.
                source=np.where(src.sum(1,keepdims=True)>0,src,origin)
                cross=(source[:,None,:]@overlap)[:,0]
                improve=(source[:,None,:]@gain)[:,0]
                near_in=np.roll(best_out,1,0)*f['pre'][:,None]
                near_out=np.roll(best_in,-1,0)*f['post'][:,None]
                work=(demand@pos)/cpu
                loc=(sites+z[10]*work+z[12]*x.sum(0)/3+
                     (z[13]*improve+z[14]*inbound+z[16]*cross+z[18]*near_in)*st[:,4:5]*20+
                     (z[15]*outbound+z[19]*near_out)*st[:,5:6]*20+
                     z[17]*current*1000)/t
            else:
                loc=(sites+z[10]*ratios[:,0]+z[11]*ratios[:,1]+z[12]*x.sum(0)/5+
                     z[14]*inbound*st[:,4:5]*10+z[15]*outbound*st[:,5:6]*10+
                     z[16]*cross+z[17]*current*10)
            # First normalize across physically available stages, then across hosts.
            # This gives no preference to stages simply because they fit more nodes.
            sl=np.r_[np.where(valid,marginal,-np.inf),z[22] if can_end else -np.inf]
            if self.route:
                # Unit mass per feasible stage on average. A common shift of all
                # stage scores cannot change the probability of stopping.
                count=int(np.count_nonzero(valid))
                if count:
                    cond=logsoftmax(sl[:S]/t)
                    sl[:S]=cond+np.log(count)
                sl[-1]/=t
            if not np.isfinite(sl).any():
                raise RuntimeError("prefix without a legal extension")
            ls=logsoftmax(sl)
            if record is None:
                i=int((ls+rng.gumbel(size=S+1)).argmax())
            else:
                i=int(record['actions'][k])//N
            if not self.route:
                grad_jobs-=np.exp(ls[:S])
            elif i!=S:
                grad_jobs-=np.exp(cond)
            h=float(-np.dot(np.exp(ls[np.isfinite(ls)]),ls[np.isfinite(ls)]))
            entries.append(int(mask.sum())+int(can_end))
            if i==S:
                if not can_end:
                    raise ValueError("illegal stop")
                actions.append(STOP)
                lp.append(float(ls[i]))
                entropy.append(h)
                break
            grad_jobs[i]+=1
            ll=logsoftmax(np.where(mask[i],loc[i],-np.inf))
            j=int((ll+rng.gumbel(size=N)).argmax()) if record is None else int(record['actions'][k])%N
            if not mask[i,j]:
                raise ValueError("illegal addition")
            grad_sites[i]-=np.exp(ll)
            grad_sites[i,j]+=1
            actions.append(i*N+j)
            lp.append(float(ls[i]+ll[j]))
            entropy.append(h-float(np.dot(np.exp(ll[mask[i]]),ll[mask[i]])))
            x[i,j]=1
            remaining[j]-=st[i,6:]
            if amount[i]==0:
                required[i]=f['r'][:,j].astype(bool)
            else:
                required[i]&=f['r'][:,j].astype(bool)
            if self.route:
                overlap[i]=np.einsum('oe,oje->oj',required[i],edge_time)
                if amount[i]:
                    best_in[i]=np.minimum(best_in[i],travel[:,j])
                    best_out[i]=np.minimum(best_out[i],travel[j])
                else:
                    best_in[i]=travel[:,j]
                    best_out[i]=travel[j]
                gain[i]=np.maximum(0.,best_in[i,:,None]-travel)
            else:
                overlap[i]=np.einsum('oe,oje->oj',required[i],f['r'])
            amount[i]+=1
            capacity[i]+=cpu[j]
        if not actions or actions[-1]!=STOP or not np.isfinite(lp).all():
            raise RuntimeError("invalid joint probability")
        if record is not None and not np.array_equal(x,record['x']):
            raise ValueError("layout changed")
        return dict(x=x,actions=np.asarray(actions,np.int64),logp=np.asarray(lp),z=z,
                    logz=logz,choices=np.asarray(entries),entropy=np.asarray(entropy),
                    dz=(z-mu)/(sigma**2),ds=grad_sites/t,dj=grad_jobs/t)

    def score(self,s,prev,path):
        # Vector-Jacobian product for the executed Gaussian and categorical sequence.
        # The stored action and latent are held fixed, including all resource masks.
        mu,sites,jobs=self(make_inputs(s,prev))
        return (mu*f32(path['dz'])).sum()+(sites*f32(path['ds'])).sum()+(jobs*f32(path['dj'])).sum()
