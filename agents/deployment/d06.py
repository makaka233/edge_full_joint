"""D06. One legal matrix from three independent score subspaces."""
import math
import torch
from torch import nn

from .actor import GraphStep, Interaction, attention
from .parallel import ResidualPlacement
from simulation.demand import H
from simulation.native.configuration import _cpp_array
from simulation.native.paths import PROJECT
from simulation.topology import (CPU, INPUT, OUT, WORK, RAMSSD_NODE, RAMSSD_STAGE,
                                 LINK_BW, P, PATHS, SERVICES, STAGE_SERVICE)

BLOCKS = ('global','allocation','location')
SIGMA = .5


class Matrix(ResidualPlacement):
    """Scores are carried as dense tensors, with zeroes outside the fit set."""
    def __init__(self, stage=None, node=None):
        super().__init__(stage,node)
        mask = self.groups[self.group_id]
        self.register_buffer('fit',mask,persistent=False)
        self.width = int(mask.sum())

    def split(self,z):
        x = z.double()*self.fit
        g = self.fit*(x.sum((-2,-1),keepdim=True)/self.width)
        r = self.fit*(x.sum(-1,keepdim=True)/self.fit.sum(-1,keepdim=True))
        return torch.stack((g,r-g,x-r),dim=-3)

    def _match(self, together, alpha, beta):
        # ParallelPlacement._coverage's nested prefix match, starting at
        # D06's locked votes instead of recomputing D01's preferred hosts.
        shared = together.any(-2)
        single = ~together.any(-1)

        # Within-group singleton rank. Rank ties break by original index.
        order = alpha.argsort(descending=True, stable=True)
        rank = order.argsort()
        before = rank.unsqueeze(-2) <= rank.unsqueeze(-1)
        peers = self.group_id[:, None] == self.group_id
        r = (before & peers & single.unsqueeze(-2)).sum(-1)

        # Prefix matching in decreasing beta order. For each prefix of
        # hosts, F_g = Q_g + min(0, min_{l<=g}(C_l-Q_l)), Q_g=sum_{k<=g} q_k.
        q = (single.unsqueeze(-2) & self.member).sum(-1)
        total = q.cumsum(-1).unsqueeze(-1)
        pos = beta.argsort(descending=True, stable=True)
        free = self.groups & ~shared.unsqueeze(-2)
        c = free.gather(-1, pos.unsqueeze(-2).expand_as(free)).cumsum(-1)
        f = total + (c-total).cummin(-2).values.clamp_max(0)
        d = f.diff(dim=-2, prepend=torch.zeros_like(f[..., :1, :]))
        prefixes = d.index_select(-2, self.group_id)
        hit = (prefixes == r[..., None]) & (r[..., None] > 0)
        hit &= prefixes.diff(dim=-1, prepend=torch.zeros_like(prefixes[..., :1])) > 0
        placed = hit.gather(-1, pos.argsort().unsqueeze(-2).expand_as(hit))
        witness = together | (single[..., None] & placed)
        if not (witness.sum(-1) == 1).all():
            raise RuntimeError("Coverage invariant failed")
        return witness

    def _scores(self,latent):
        if latent.shape[-2:] != self.fit.shape or not torch.isfinite(latent).all():
            raise ValueError('expected finite stage-node scores')
        z = latent.double()
        loc = self.split(z)[...,2,:,:].masked_fill(~self.fit,-torch.inf)
        alpha,host = loc.max(-1)
        beta = loc.amax(-2)
        votes = host[...,None] == torch.arange(self.cols,device=z.device)
        # Only actual votes compete. Priority on each host is the winning
        # row's location score. Leave all initially rejected rows unmatched.
        by_host = votes.transpose(-1,-2)
        order = loc.transpose(-1,-2).masked_fill(~by_host,-torch.inf).argsort(
            dim=-1,descending=True,stable=True)
        actual = by_host.gather(-1,order)
        prefix = (self.stage[order]*actual[...,None]).cumsum(-2)
        accepted = actual & (prefix <= self.node[:,None,:]+1e-9).all(-1)
        take = torch.zeros_like(actual).scatter_(-1,order,accepted).transpose(-1,-2)
        busy = take.sum(-2)>=2
        locks = take & busy.unsqueeze(-2)
        solo = take.any(-1) & ~locks.any(-1)
        # C_g - Q_g is the capacity available for singleton locks that
        # consume a more constrained host. All prefixes are tested together.
        free = (self.groups & ~busy.unsqueeze(-2)).sum(-1)
        need = (~locks.any(-1).unsqueeze(-2) & self.member).sum(-1).cumsum(-1)
        group = torch.arange(len(self.groups),device=z.device)
        debit = self.groups.T[host] & (self.group_id[:,None]>group) & solo[...,None]
        rank = alpha.masked_fill(~solo,-torch.inf).argsort(dim=-1,descending=True,stable=True)
        ordered = debit.gather(-2,rank[...,None].expand_as(debit))
        safe = (ordered.cumsum(-2)<=(free-need).unsqueeze(-2)).all(-1)
        keep = safe.gather(-1,rank.argsort()) & solo
        witness = self._match(locks | (votes & keep[...,None]),alpha,beta)
        return witness,z.masked_fill(~self.fit,-torch.inf)


class Features(nn.Module):
    """Fixed physical tensors. No seed, phase, latent mode or future input."""
    def __init__(self,pressure=False):
        super().__init__()
        self.pressure = pressure
        if pressure:
            from simulation.demand_mix import BASE
            self.register_buffer('nominal',torch.tensor(BASE,dtype=torch.float32),persistent=False)
        chain = [(i,j) for c in SERVICES for i,j in zip(c,c[1:])]
        links = [(i,j) for a,b,_ in P['edges'] for i,j in ((a,b),(b,a))]
        text = (PROJECT/'simulation/native/scenario.hpp').read_text(encoding='utf8')
        route = torch.tensor(_cpp_array(text,'ROUTE'))
        paths = torch.zeros(32,32,105)
        paths.scatter_(-1,route+1,1.)
        for key,x in [('chain',chain),('links',links)]:
            self.register_buffer(key,torch.tensor(x).T.contiguous(),persistent=False)
        self.register_buffer('service',torch.tensor(STAGE_SERVICE),persistent=False)
        self.register_buffer('paths',paths[...,1:],persistent=False)
        for key,x in [('work',WORK),('inp',INPUT),('out',OUT),('size',RAMSSD_STAGE),
                      ('capacity',CPU),('storage',RAMSSD_NODE),('path',PATHS),('bw',LINK_BW)]:
            self.register_buffer(key,torch.tensor(x,dtype=torch.float32),persistent=False)

    def forward(self,o):
        n = min(2,len(o.counts))
        hist = o.old.new_zeros(2,32,10)
        if n:
            hist[:n] = o.counts[-n:].flip(0)/H
        valid = o.old.new_tensor([n>0,n==2])
        rate = hist.sum(1)[:,self.service]
        work = rate*self.work
        totals = work.sum(1)
        shares = work/totals[:,None].clamp_min(1.e-8)
        load = o.old.T@self.size/self.storage
        queued = o.cpu.sum(0)/self.capacity
        flight = o.inflight.sum(0)/self.capacity
        line = o.wired/self.bw
        global_x = torch.cat((valid,totals.log1p(),load.mean(0),
            torch.stack([v.mean() for v in (queued,flight,line)]).log1p()))
        stage = torch.cat((torch.stack((self.work,self.inp,self.out,o.old.sum(1),
            o.old@self.capacity,o.cpu.sum(1),o.inflight.sum(1)),1).log1p(), self.size.log1p(),
            work.T.log1p(),shares.T,((shares[0]-shares[1])*valid[1])[:,None],
            valid.expand(len(self.work),2)),1)
        node = torch.cat((self.capacity[:,None].log1p(),self.storage.log1p(),load,
            queued[:,None].log1p(),flight[:,None].log1p(),hist.transpose(0,1).flatten(1).log1p()),1)
        flow = self.inp[self.chain[1]]
        edges = torch.stack((flow,rate[0,self.chain[1]]*flow),-1).log1p()
        wire = torch.stack((self.bw,line),-1).log1p()
        local = hist[:,:,self.service].transpose(1,2)
        first = torch.ones_like(self.inp)
        first[self.chain[1]] = 0
        path_load = self.paths@line
        ingress = (local[0]@(self.path)*self.inp[:,None]+local[0]@path_load)
        ingress = first[:,None]*ingress/rate[0,:,None].clamp_min(1.e-8)
        pair = torch.stack((o.old,local[0].log1p(),local[1].log1p(),ingress.log1p(),
                   o.cpu.log1p(),o.inflight.log1p(),(self.work[:,None]/self.capacity).log1p(),
                   *(self.size[:,None]/self.storage).unbind(-1)),-1)
        if self.pressure:
            requested = rate[0] if n else self.nominal[self.service]
            demand = requested[:,None]*self.work[:,None]/self.capacity
            pair = torch.cat((pair,demand.log1p()[...,None]),dim=-1)
        cost = flow[:,None,None]*self.path+path_load
        return global_x,stage,node,pair,self.chain,edges,self.links,wire,cost


class Global(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9,d),nn.GELU(),nn.Linear(d,1))

    def forward(self,f,fit):
        return self.net(f[0]).double()*fit/math.sqrt(int(fit.sum()))


class Spatial(nn.Module):
    def __init__(self,d,heads,layers,location,shape,pressure=False):
        super().__init__()
        self.location = location
        self.stage = nn.Linear(16,d)
        self.node = nn.Linear(27,d)
        self.stages = nn.ModuleList(GraphStep(d) for _ in range(layers))
        self.nodes = nn.ModuleList(GraphStep(d) for _ in range(layers))
        self.cross = nn.MultiheadAttention(d,heads,batch_first=True)
        if location:
            self.reverse = nn.MultiheadAttention(d,heads,batch_first=True)
            self.pair = nn.Linear(9,d)
            self.mix = nn.ModuleList(Interaction(d,heads) for _ in range(layers))
            self.bias = nn.Parameter(torch.randn(shape)*.75)
        else:
            self.compare = nn.MultiheadAttention(d,heads,batch_first=True)
            self.bias = nn.Parameter(torch.zeros(shape[0],1))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d,1)
        if location and pressure:
            # Keep every existing draw and parameter unchanged. This is the
            # tenth input column, expressed separately for checkpoint reuse.
            self.pressure_weight = nn.Parameter(torch.zeros(d))
        else:
            self.register_parameter('pressure_weight',None)

    def forward(self,f,fit):
        _,s,h,pair,chain,edges,links,wire,cost = f
        s,h = self.stage(s),self.node(h)
        for a,b in zip(self.stages,self.nodes):
            s,h = a(s,chain,edges),b(h,links,wire)
        x = s+attention(self.cross,s,h)
        if self.location:
            y = h+attention(self.reverse,h,s)
            cells = x[:,None]+y+self.pair(pair[...,:9])
            if self.pressure_weight is not None:
                cells = cells+pair[...,9,None]*self.pressure_weight
            cells = self.norm(cells)
            for layer in self.mix:
                cells = layer(cells,chain,cost)
            raw = (self.out(cells).squeeze(-1)+self.bias).double()*fit
            return raw-fit*(raw.sum(-1,keepdim=True)/fit.sum(-1,keepdim=True))
        raw = (self.out(self.norm(x+attention(self.compare,x,x)))+self.bias).double()*fit
        return raw-fit*(raw.sum()/fit.sum())


class Actor(nn.Module):
    def __init__(self,d=128,heads=4,layers=2,*,pressure=False):
        super().__init__()
        self.decode = Matrix()
        self.features = Features(pressure=pressure)
        self.blocks = nn.ModuleList([Global(d),Spatial(d,heads,layers,False,self.decode.fit.shape),
                                     Spatial(d,heads,layers,True,self.decode.fit.shape,pressure=pressure)])

    def forward(self,obs):
        f = self.features(obs)
        return torch.stack([net(f,self.decode.fit) for net in self.blocks])

    @torch.no_grad()
    def propose(self,obs,keys=None):
        """Row zero is always the preselected action. Other rows are training only."""
        mu = self(obs)
        if keys is None:
            return self.decode(mu.sum(0))
        if len(keys)!=6 or len(set(keys))!=6:
            raise ValueError('six independent keys required')
        samples = []
        for j,key in enumerate(keys):
            gen = torch.Generator(device=mu.device).manual_seed(key)
            white = torch.randn(self.decode.fit.shape,dtype=mu.dtype,device=mu.device,generator=gen)
            samples.append(mu[j%3]+SIGMA*self.decode.split(white)[j%3])
        base,other = torch.stack(samples).chunk(2)
        blocks = base.expand(4,-1,-1,-1).clone()
        idx = torch.arange(3,device=mu.device)
        blocks[1+idx,idx] = other
        return self.decode(blocks.sum(1)),base,other
