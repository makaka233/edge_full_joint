"""Independent dense and enumerated reference. No native scores or adjoints."""
import math
from itertools import product

import torch


class Reference:
    def __init__(self,catalog):
        self.groups = catalog["groups"]
        self.n = len(catalog["caps"])
        self.sizes = [len(g) for g in self.groups]
        self.D = math.prod(m+1 for m in self.sizes)
        self.counts = torch.tensor([t[::-1] for t in product(
            *(range(m+1) for m in self.sizes[::-1]))])
        need = torch.tensor(catalog["need"])
        demand = self.counts @ need[[g[0] for g in self.groups]]
        self.ids = [torch.where((demand<=torch.tensor(c)).all(1))[0] for c in catalog["caps"]]
        self.options = [self.counts[idx] for idx in self.ids]
        self.widths = [len(x) for x in self.ids]
        self.masks = [[[m for m in range(1<<size) if m.bit_count()==k]
                       for k in range(size+1)] for size in self.sizes]
        if self.masks!=catalog["subsets"] or [x.tolist() for x in self.options]!=catalog["options"]:
            raise AssertionError("incompatible native support or packing order")

    def encode(self,x):
        y = []
        for j,opts in enumerate(self.options):
            v = torch.stack([x[g,j].sum() for g in self.groups])
            y.append(torch.where((opts==v).all(1))[0].item())
        return tuple(y)

    def energies(self,sc):
        # Explicit sum over each cardinality. Matrix columns retain original order.
        terms = []
        for ids,choices in zip(self.groups,self.masks):
            a = sc.a[:,ids,:]
            per_k = []
            for masks in choices:
                incidence = a.new_tensor([[bool(m&(1<<i)) for i in range(len(ids))] for m in masks])
                val = torch.einsum("mi,zin->znm",incidence,a)
                per_k.append(torch.logsumexp(val,-1)-math.log(len(masks)))
            terms.append(torch.stack(per_k,-1))
        return [res+sum(t[:,j,opts[:,h]] for h,t in enumerate(terms))
                for j,(res,opts) in enumerate(zip(sc.psi.split(self.widths,dim=1),self.options))]

    def identities(self,sc,y,phi):
        off = 0
        for h,ids in enumerate(self.groups):
            for j,k in enumerate(y):
                masks = self.masks[h][self.options[j][k,h].item()]
                inc = sc.a.new_tensor([[bool(m&(1<<i)) for i in range(len(ids))] for m in masks])
                u = sc.a[:,ids,j] @ inc.T + phi[:,off:off+len(masks)]
                off += len(masks)
                yield h,j,ids,masks,u
        if off!=phi.size(1):
            raise AssertionError("unexpected identity dimension")

    def bit(self,x,ids,j):
        return sum((int(x[i,j])<<k) for k,i in enumerate(ids))

    def dense(self,sc,x,y,phi):
        """Full-width single-sequence recurrence in physical node order."""
        if y!=self.encode(x):
            raise AssertionError("Y differs from matrix")
        cols = self.energies(sc)
        # Rebuild all deficits from scratch without native transitions or pruning.
        strides = [math.prod(1+m for m in self.sizes[:h]) for h in range(len(self.sizes))]
        used = torch.cat(self.ids).unique()
        tr = torch.zeros((used.numel(),self.D),dtype=torch.long)
        for h,w in enumerate(strides):
            d = self.counts[:,h]
            tr += (d[None,:]-d[used,None]).clamp_min(0)*w
        mass = sc.a.new_zeros(2,self.D)
        mass[:,0] = 1
        num = 0.
        for j in reversed(range(self.n)):
            weights = cols[j].log_softmax(-1)
            num = num + weights[:,y[j]]
            # Row-normalization cancels between observed path and normalizer.
            idx = tr[torch.searchsorted(used,self.ids[j])]
            mass = torch.stack([weights[z].exp() @ mass[z][idx] for z in range(2)])
        ly = num-mass[:,-1].log()
        lb = 0.
        # Independent forward union-of-seen-identities recurrence.
        for h,j,ids,masks,u in self.identities(sc,y,phi):
            if j==0:
                size = 1<<len(ids)
                seen = sc.a.new_zeros((2,size))
                seen[:,0] = 1
            loc = u.log_softmax(-1)
            lb = lb + loc[:,masks.index(self.bit(x,ids,j))]
            dst = torch.tensor(masks)[:,None] | torch.arange(size)[None,:]
            product_mass = loc.exp()[:,:,None]*seen[:,None,:]
            seen = torch.zeros_like(seen).scatter_add(1,dst.flatten().expand(2,-1),product_mass.flatten(1))
            if j==self.n-1:
                lb = lb - seen[:,-1].log()
        yz = sc.gate.log_softmax(0)+ly
        xz = yz+lb
        lx,py = xz.logsumexp(0),yz.logsumexp(0)
        return torch.stack((lx,py,lx-py)),yz.softmax(0),xz.softmax(0)

    def exhaustive(self,net,sc):
        """Only for 3x3. Sum directly over Y, then over X within each Y."""
        groups = {}
        for bits in product((0,1),repeat=9):
            x = torch.tensor(bits,dtype=torch.uint8).view(3,3)
            if not x.sum(1).all():
                continue
            n = x[:2].sum(0)
            b = x[2].long()
            if (n+2*b>torch.tensor([3,3,4])).any() or (2*n+b>4).any():
                continue
            groups.setdefault(self.encode(x),[]).append(x)
        if (len(groups),sum(map(len,groups.values())))!=(70,174):
            raise AssertionError("support oracle")
        f = self.energies(sc)
        e = torch.stack([sum(row[:,k] for row,k in zip(f,y)) for y in groups])
        zy = sc.gate.log_softmax(0) + e.log_softmax(0)
        for yz,(y,xs) in zip(zy,groups.items()):
            u = 0.
            for _,j,ids,masks,scores in self.identities(sc,y,net.phi(sc,y)):
                u = u+scores[:,[masks.index(self.bit(x,ids,j)) for x in xs]]
            lx = (yz[:,None]+u.log_softmax(1)).logsumexp(0)
            ly = yz.logsumexp(0).expand_as(lx)
            yield xs,torch.stack((lx,ly,lx-ly),dim=1)
