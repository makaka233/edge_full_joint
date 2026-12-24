"""Conditional joint deployment Actor. No optimizer, rollout or lookahead."""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class History:
    # One decision boundary. Continuous inputs are on fixed, normalized scales.
    cells: torch.Tensor  # [S,N,7] current/past arrival rates, history-valid, pending, age, prior X, prior-valid
    nodes: torch.Tensor  # [N,2] remaining CPU work and recent pressure
    links: torch.Tensor  # [E,2] remaining link work and recent pressure
    clock: torch.Tensor  # [3] cumulative residence, rolling backlog duration, time left
    # Optional only for the frozen REBUILD165 fixtures. The online adapter
    # passes fresh values on every decision; existing records stay immutable.
    cpu: Optional[torch.Tensor] = None          # [N] current physical capacity
    demand: Optional[torch.Tensor] = None       # [S,3] work, input, downstream transfer


@dataclass(frozen=True)
class Scores:
    gate: torch.Tensor
    a: torch.Tensor
    psi: torch.Tensor
    hidden: torch.Tensor
    forecast: torch.Tensor
    version: tuple


class Relation(nn.Module):
    """Four heads: same stage, same host, directed chain, all positions."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.qkv = nn.Linear(128,384)
        self.path = nn.Linear(3,1,bias=False)
        self.flow = nn.Linear(128,1)
        self.out = nn.Linear(129,128)
        self.ff = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,192),nn.SiLU(),nn.Linear(192,128))

    def forward(self,x,links,routes,prev,mask):
        s,n,_ = x.shape
        h = self.norm(x)
        q,k,v = self.qkv(h).reshape(s*n,3,4,32).permute(1,2,0,3)
        att = q @ k.transpose(1,2) / (32**.5)
        # Project a soft chain-flow proposal onto the actual directed links,
        # then broadcast total shared usage back to every path that uses it.
        demand = F.softplus(self.flow(h).squeeze(-1))
        pair = demand.T @ prev.T @ demand / s
        shared = (routes.flatten(0,1).T @ pair.flatten()) / n
        path = routes @ (self.path(links).squeeze(-1) + torch.log1p(shared))
        bias = prev[:,None,:,None] * path.T[None,:,None,:]
        bias = (bias + bias.permute(2,3,0,1)).reshape(s*n,s*n)
        att = torch.stack((att[0],att[1],att[2]-bias,att[3]))
        att = att.masked_fill(~mask,float("-inf")).softmax(-1)
        msg = (att @ v).transpose(0,1).reshape(s,n,128)
        incoming = (prev @ demand) @ path / n
        outgoing = (prev.T @ demand) @ path.T / n
        x = x + self.out(torch.cat((msg,(incoming+outgoing).unsqueeze(-1)),dim=-1))
        return x + self.ff(x)


class Actor(nn.Module):
    """All scorer inputs are observable before X. Only phi additionally reads Y."""
    def __init__(self,catalog,*,ordered=False):
        super().__init__()
        groups = catalog["groups"]
        self._owner = object()
        self.groups = groups
        self.subsets = catalog["subsets"]
        self.s = s = len(catalog["need"])
        self.n = n = len(catalog["caps"])
        self.g = ng = len(groups)
        self.e = len(catalog["bandwidth"])
        self.widths = [len(row) for row in catalog["options"]]

        def buf(name,t):
            self.register_buffer(name,t,persistent=False)
            return t

        def real(values):
            return torch.as_tensor(values,dtype=torch.get_default_dtype())

        st = real(catalog["stages"])
        sid = st[:,0].long()
        need,caps = real(catalog["need"]),real(catalog["caps"])
        buf("feasible",(need[:,None,:]<=caps[None,:,:]).all(-1))
        service = F.one_hot(sid,num_classes=8).to(st)
        buf("stage",torch.cat((service,st[:,1:3]/3,torch.log1p(st[:,3:])/4,
                               need/real([24,330])),dim=1))
        buf("host",torch.cat((real(catalog["nodes"])/32,caps/real([40,640])),dim=1))
        buf("routes",real(catalog["routes"]))
        buf("bandwidth",torch.log1p(real(catalog["bandwidth"]))/6)
        prev = buf("prev",((sid[:,None]==sid[None,:]) &
                           (st[:,None,1]==st[None,:,1]+1)).to(st))
        ii = torch.arange(s).repeat_interleave(n)
        jj = torch.arange(n).repeat(s)
        same = ii[:,None]==ii[None,:]
        host = jj[:,None]==jj[None,:]
        adjacent = (prev+prev.T).bool()[ii[:,None],ii[None,:]] | (same & host)
        buf("mask",torch.stack((same,host,adjacent,torch.ones_like(same))))
        buf("sizes",real([len(g) for g in groups]))
        buf("col",torch.arange(n).repeat_interleave(torch.tensor(self.widths)))
        buf("counts",torch.tensor([a for row in catalog["options"] for a in row],dtype=torch.long))
        buf("start",torch.tensor([0]+self.widths[:-1]).cumsum(0))
        # Full central mask order and group membership, including the empty set.
        members = torch.zeros(ng,1<<max(map(len,groups)),s)
        for h,group in enumerate(groups):
            for m in range(1<<len(group)):
                for b,i in enumerate(group):
                    members[h,m,i] = (m>>b)&1
        buf("members",members)
        self.encode = nn.Linear(self.stage.shape[-1]+3+7+2+3+1,128)
        self.layers = nn.ModuleList(Relation() for _ in range(3))
        self.norm = nn.LayerNorm(128)
        self.predict = nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,8))
        self.fuse = nn.Linear(128+13,128)
        self.components = nn.Parameter(torch.empty(2,128))
        self.gate = nn.Linear(128,2)
        self.position = nn.Linear(128,1)
        self.resource = nn.Sequential(nn.Linear(128+ng,64),nn.SiLU(),nn.Linear(64,1))
        self.y_embed = nn.Sequential(nn.Linear(ng+128,32),nn.SiLU())
        self.identity = nn.Sequential(nn.Linear(128+128+64+ng,64),nn.SiLU(),nn.Linear(64,1))
        for mod in self.modules():
            if isinstance(mod,nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.xavier_uniform_(self.components)
        for mod in (self.gate,self.position,self.resource[-1],self.identity[-1]):
            nn.init.normal_(mod.weight,std=.015)

        # Construct last so paired initializations share every legacy parameter.
        self.physical168 = None  # enabled only by the formal ordered policy
        self.time_map = None
        if ordered:
            self.time_map = nn.Linear(48,128,bias=False)
            nn.init.xavier_uniform_(self.time_map.weight)
            buf("service_id",sid)

    def version(self):
        # Catch cross-policy/cross-catalog use, state reloads and ordinary
        # in-place parameter updates between the two conditional heads.
        return self._owner,self.stage.dtype,self.stage.device,tuple(
            (id(p),p._version) for p in self.parameters())

    def require_current(self,sc):
        if sc.version!=self.version():
            raise ValueError("stale scores or different Actor")

    def forward(self,h):
        version = self.version()
        s,n = self.s,self.n
        for arr,shape in ((h.cells,(s,n,7)),(h.nodes,(n,2)),(h.links,(self.e,2)),(h.clock,(3,))):
            if arr.shape!=shape or arr.dtype!=self.stage.dtype or not torch.isfinite(arr).all():
                raise ValueError("history shape, precision or finiteness")
        # Invalid histories and absent previous layouts cannot leak values.
        if self.time_map is not None:
            from .temporal167 import inputs
            h,sequence = inputs(h,self.service_id)
        cells = h.cells
        cells = torch.cat((cells[...,:2]*cells[...,2:3],cells[...,2:5],
                           cells[...,5:6]*cells[...,6:7],cells[...,6:7]),dim=-1)
        host,stage = self.host,self.stage
        if h.cpu is not None or h.demand is not None:
            for arr,shape in ((h.cpu,(n,)),(h.demand,(s,3))):
                if (arr is None or arr.shape!=shape or arr.dtype!=stage.dtype or
                        not torch.isfinite(arr).all() or not (arr>0).all()):
                    raise ValueError("invalid dynamic resource inputs")
            host = torch.cat((h.cpu[:,None]/32,host[:,1:]),dim=1)
            stage = torch.cat((stage[:,:10],torch.log1p(h.demand)/4,stage[:,13:]),dim=1)
        node = torch.cat((host,h.nodes),dim=1)
        x = self.encode(torch.cat((stage[:,None,:].expand(-1,n,-1),
                          node[None,:,:].expand(s,-1,-1),cells,h.clock.expand(s,n,-1),
                          self.feasible[...,None].to(cells)),dim=-1))
        if self.time_map is not None:
            # Project once per AP and service, then gather by stage.
            x = x + self.time_map(sequence).transpose(0,1)[self.service_id]
        if self.physical168 is not None:
            if self.time_map is None or h.split.shape!=(32,2) or h.risk_bins.shape!=(8,):
                raise ValueError("incomplete REBUILD168 history")
            extra = torch.cat((h.split,h.risk_bins.expand(n,-1)),dim=-1)
            if not torch.isfinite(extra).all() or (extra<0).any() or (h.risk_bins>1).any():
                raise ValueError("invalid pressure history")
            x = x + self.physical168(extra).unsqueeze(0)
        links = torch.cat((self.bandwidth[:,None],h.links),dim=1)
        for layer in self.layers:
            x = layer(x,links,self.routes,self.prev,self.mask)
        x = self.norm(x)
        # Two conditional four-dimensional summaries. Do not assign an
        # observed "present" event or a nonzero contrast to an impossible bit.
        off,on = self.predict(x).chunk(2,dim=-1)
        ok = self.feasible[...,None].to(x)
        aux = torch.cat((off,on*ok,(on-off)*ok,ok),dim=-1)
        state = self.fuse(torch.cat((x,aux),dim=-1))
        gate = self.gate(state.mean((0,1)))
        z = F.silu(state.unsqueeze(0)+self.components[:,None,None,:])
        a = self.position(z).squeeze(-1)
        options = (self.counts/self.sizes).unsqueeze(0).expand(2,-1,-1)
        psi = self.resource(torch.cat((z.mean(1)[:,self.col,:],options),dim=-1)).squeeze(-1)
        return Scores(gate,a,psi,z,aux,version)

    def phi(self,sc,y):
        # y is a vector of column-local option ids. No identity has been drawn.
        self.require_current(sc)
        if len(y)!=self.n or any(v<0 or v>=w for v,w in zip(y,self.widths)):
            raise ValueError("invalid resources")
        selected = self.counts[self.start+torch.as_tensor(y,device=self.start.device)]
        counts = selected/self.sizes
        candidates = [(h,j,m) for h,row in enumerate(selected.T.tolist())
                      for j,k in enumerate(row) for m in self.subsets[h][k]]
        h,j,mask = torch.tensor(candidates,device=self.start.device).T
        subset = self.members[h,mask,:]
        # Gather only members of each candidate subset at the specified node.
        positions = sc.hidden.transpose(1,2)
        picked = (positions[:,j,:,:]*subset[None,:,:,None]).sum(2)
        node = positions.mean(2)
        yctx = self.y_embed(torch.cat((node,counts.expand(2,-1,-1)),dim=-1))
        global_y = yctx.mean(1,keepdim=True).expand(-1,j.numel(),-1)
        group = F.one_hot(h,num_classes=self.g).to(node).expand(2,-1,-1)
        return self.identity(torch.cat((picked,node[:,j],yctx[:,j],global_y,group),dim=-1)).squeeze(-1)
