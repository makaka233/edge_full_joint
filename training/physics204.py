"""Shared prefix/complete physical graph. No policy or simulator calls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(i,o,w=64):
    return nn.Sequential(nn.Linear(i,w),nn.SiLU(),nn.Linear(w,o))


class Graph:
    def __init__(self,obs,device='cpu'):
        self.a=lambda x: torch.as_tensor(x,device=device,dtype=torch.float32)
        self.idx=lambda x:torch.as_tensor(x,device=device,dtype=torch.long)
        self.off=obs['offset']
        self.i,self.n=obs['work'].shape
        self.b=len(self.off)-1
        self.biz=self.idx(np.repeat(np.arange(self.b),np.diff(self.off)))
        self.first=self.idx(self.off[:-1])
        self.layers=[self.idx(self.off[:-1][np.diff(self.off)>t]+t) for t in range(int(max(np.diff(self.off))))]
        for key in ('work','cpu','bw','prop','inputs','p','r','s','ram','ssd','data'):
            setattr(self,key,self.a(obs[key]))
        self.pinned=self.a(obs.get('pinned',np.zeros_like(obs['work'])))
        self.old=self.a(obs.get('prev',np.zeros_like(obs['work'])))
        self.back=self.a(obs['backlog'])
        self.d=self.a(obs['demand']).T
        self.history=self.a(obs.get('past',obs['demand'][None])).permute(2,1,0)
        self.valid=self.a(obs.get('valid',np.ones(self.history.size(2))))
        self.paths,self.edges=map(self.idx,np.nonzero(obs['routes'].reshape(self.n**2,-1)))
        self.m=len(self.bw)
        self.volume=self.data.roll(1)
        self.volume[self.first]=self.inputs
        self.start=torch.zeros_like(self.p)
        self.start[self.first]=1
        self.pos=self.idx(np.arange(self.i))-self.first[self.biz]
        self.single=self.work/torch.minimum(self.cpu[None],self.p[:,None])


def reduce_to(v,k,n):
    return v.new_zeros((n,)+v.shape[1:]).index_add(0,k,v)


def aggregate(v,k,n,attention):
    val=reduce_to(v,k,n)
    peak=v.new_zeros(n,v.size(-1)).scatter_reduce(0,k[:,None].expand_as(v),v,'amax',include_self=False)
    weight=torch.sigmoid(attention(v))
    avg=reduce_to(v*weight,k,n)/(1e-6+reduce_to(weight,k,n))
    return torch.cat([val,peak,avg],-1)


class Physics(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.ConstantPad1d((2,0),0),nn.Conv1d(2,32,3),nn.SiLU(),
                                    nn.ConstantPad1d((2,0),0),nn.Conv1d(32,32,3),nn.SiLU())
        self.history_attention=nn.Linear(32,1)
        self.presence=nn.Linear(64,1)
        self.business=mlp(35,64)
        self.stage=mlp(72,64)
        self.host=mlp(6,64)
        self.resource=mlp(4,32)
        self.cell=mlp(64*2+32+7,64,128)
        self.update=mlp(70,64)
        self.left=nn.Linear(64,16)
        self.right=nn.Linear(64,16)
        self.orig=nn.Linear(32,16)
        self.route=mlp(32*3+2,16,32)
        self.ratt=nn.Linear(32,1)
        self.att=nn.Linear(16,1)
        self.trans=nn.Linear(16,4)
        self.volume_embed=nn.Linear(1,16)
        self.link=nn.GRUCell(3*16+1,32)
        self.compute=nn.GRUCell(3*16+1,64)
        self.refresh=nn.GRUCell(16+16+64+2,64)
        self.rate=mlp(64,1)
        self.readout=mlp(64+64+16+4,6,128)
        self.norm=nn.LayerNorm(64)

    def static(self,z):
        hist=torch.stack([torch.log1p(z.history)*z.valid,z.valid.expand_as(z.history)],2)
        sequence=self.temporal(hist.flatten(0,1)).transpose(1,2)
        weights=self.history_attention(sequence).squeeze(2).masked_fill(z.valid==0,-1e9).softmax(1)
        emb=(sequence*weights[...,None]*z.valid[None,:,None]).sum(1).reshape(z.b,z.n,32)
        counts=z.d.sum(1)
        b=self.business(torch.cat((emb.mean(1),torch.log1p(counts[:,None]),
                 z.inputs[:,None],z.a(np.diff(z.off))[:,None]),1))
        st=self.stage(torch.cat([b[z.biz],torch.stack([z.pos.float(),z.start,z.p/4,
            torch.log1p(z.r),torch.log1p(z.s),torch.log1p(z.data),torch.log1p(z.volume),
            z.work.mean(1)],1)],1))
        host=self.host(torch.stack([z.cpu/32,z.ram/128,z.ssd/1024,torch.log1p(z.back),
            torch.log1p(z.d.sum(0)),z.bw[:z.n]/3000],1))
        ty=torch.arange(z.m,device=b.device)//z.n
        edge=self.resource(torch.stack([z.bw/3000,(ty==0).float(),(ty==1).float(),(ty>1).float()],1))
        feat=torch.stack([z.work,z.single,z.r[:,None]/z.ram,z.s[:,None]/z.ssd,
                          torch.log1p(z.d[z.biz]),z.pinned,z.old],2)
        cell=self.cell(torch.cat([st[:,None].expand(-1,z.n,-1),
                    host[None].expand(z.i,-1,-1),emb[z.biz],feat],2))
        return b,emb,host,edge,cell

    def forward(self,z,x,short=False,static=None):
        b,emb,host,edge,base=self.static(z) if static is None else static
        n,i=z.n,z.i
        x=z.a(x)
        taken=torch.maximum((x==1).float(),z.pinned)
        flags=torch.stack([(x==-1).float(),(x==1).float(),(x==0).float(),
                (1-(z.r@taken)/z.ram).expand_as(x),(1-(z.s@taken)/z.ssd).expand_as(x),
                torch.full_like(x,float(short))],2)
        h=self.norm(base+self.update(torch.cat([base,flags],2)))
        rates=(z.d.sum(1)+1.e-5)*F.softplus(self.rate(b).squeeze(-1))
        source=(z.d+1e-9)/(z.d.sum(1,keepdim=True)+n*1e-9)*rates[:,None]
        for _ in range(2):
            pooled=aggregate(edge[z.edges],z.paths,n*n,self.ratt)
            route=self.route(torch.cat([pooled,(100*z.prop).reshape(-1,1),
                          torch.eye(n,device=h.device).reshape(-1,1)],1)).reshape(n,n,16)
            prev=self.left(h).roll(1,0)
            prev=prev.index_copy(0,z.first,self.orig(emb))
            m=torch.tanh(prev[:,:,None]+self.right(h)[:,None]+route[None]+
                self.volume_embed(torch.log1p(z.volume[:,None]))[:,None,None])
            raw=self.trans(m)
            presence=self.presence(h).squeeze(-1)
            log_availability=torch.where(x<0,F.logsigmoid(presence),0.)
            prob=(raw[...,0]+log_availability[:,None]).masked_fill((x==0)[:,None],-torch.inf).softmax(2)
            flow=torch.zeros_like(prob)
            for level,rows in enumerate(z.layers):
                count=source if not level else flow[rows-1].sum(1)
                flow=flow.index_copy(0,rows,prob[rows]*count[:,:,None])
            visits=flow.sum(1)
            byte=flow*z.volume[:,None,None]*F.softplus(raw[...,1])
            work=(flow*F.softplus(raw[...,2])).sum(1)*z.work
            offered=work.sum(0)
            traffic=reduce_to(byte.sum(0).flatten()[z.paths],z.edges,z.m)
            messages=m*(flow*torch.sigmoid(raw[...,3]))[...,None]
            port=messages.sum(0).reshape(n*n,16)[z.paths]
            v=aggregate(port,z.edges,z.m,self.att)
            edge=self.link(torch.cat([v,torch.log1p(traffic/z.bw)[:,None]],1),edge)
            incoming=messages.sum(1)
            outgoing=messages.sum(2)
            nxt=outgoing.roll(-1,0)*(z.data>0)[:,None,None]
            c=aggregate(incoming.flatten(0,1),torch.arange(n,device=x.device).repeat(i),n,self.att)
            host=self.compute(torch.cat([c,torch.log1p(offered/z.cpu)[:,None]],1),host)
            context=torch.cat([torch.asinh(incoming),torch.asinh(nxt),host.expand(i,-1,-1),
                    torch.log1p(visits)[...,None],torch.log1p(work)[...,None]],2)
            h=self.norm(self.refresh(context.flatten(0,1),h.flatten(0,1))).view(i,n,64)
        # Cost predictions by business. Nonnegative service, contention,
        # ingress and intermediate times; wire wait is a fraction of wire.
        pool=lambda t:reduce_to(t,z.biz,z.b)
        mean_h=pool((visits[...,None]*h).sum(1))/(1+pool(visits.sum(1))[:,None])
        extra=torch.stack([rates,pool(work.sum(1)),pool(byte.sum((1,2))),
                    pool((visits*z.single).sum(1))],1)
        out=self.readout(torch.cat([b,mean_h,torch.asinh(pool(incoming.sum(1))),torch.log1p(extra)],1))
        cost=F.softplus(out[:,:4])*rates[:,None]
        cpu=cost[:,0]+cost[:,1]
        wire=cost[:,2:].sum(1)
        wait=wire*torch.sigmoid(out[:,4])
        upload=rates*F.softplus(out[:,5])
        terms=torch.stack([cpu,cost[:,2],cost[:,3],cost[:,1],wait,upload],1)
        return h,dict(presence=presence,visits=visits,offered=offered,traffic=traffic,rates=rates,terms=terms,
                      flows=flow,bytes=byte,total=(cpu+wire+upload).sum().reshape(1))


def labels(z,rec,trans,seconds):
    stats=rec['stats']
    terms=np.stack([stats[:,4],stats[:,19],stats[:,20],stats[:,4]-stats[:,7],
                    stats[:,5]-stats[:,11],stats[:,3]],1)
    raw=dict(visits=rec['visits'],offered=rec['offered'],traffic=rec['traffic'],
             rates=stats[:,0],terms=terms,flows=trans[0],bytes=trans[1],total=stats[:,2].sum(keepdims=True))
    return {k:z.a(v/seconds) for k,v in raw.items()}


SCALE=dict(visits=1.,offered=1.,traffic=100.,rates=10.,terms=1.,flows=1.,bytes=10.,total=100.)


def losses(pred,real):
    a=pred['visits']
    b=real['visits']
    cross=-(b/(1.e-9+b.sum(1,keepdim=True))*torch.log((a+1e-10)/(a.sum(1,keepdim=True)+1e-8))).sum(1)
    dispatch=(cross*(b.sum(1)>0)).sum()/(b.sum(1)>0).sum().clamp_min(1)
    parts={k:F.smooth_l1_loss(torch.log1p(pred[k]/s),torch.log1p(real[k].clamp_min(0)/s))
           for k,s in SCALE.items()}
    return dispatch+parts['offered']+(parts['traffic']+parts['bytes']+parts['flows'])/3+(
        parts['visits']+parts['terms']+parts['total']+parts['rates'])/4


def difference(a,b,y,t):
    return torch.stack([F.smooth_l1_loss((a[k]-b[k])/s,(y[k]-t[k])/s)
                        for k,s in SCALE.items()]).mean()
