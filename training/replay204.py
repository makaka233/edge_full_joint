"""Teacher-forced vector replay of the very same grouped Actor distribution.

Only fixed action paths may be replayed. Sampling still uses Actor.roll and Cover.
Replay plans are independent of neural weights. No change to policy support.
"""
import numpy as np
import torch
import torch.nn.functional as F
from training.actor204 import _BITS, _relations
from training.cover204 import Cover


class Plan:
    def __init__(self,obs,trace,device='cpu'):
        cover=Cover(obs)
        i,n=cover.x.shape
        m=len(trace['groups'])
        self.i,self.n,self.m=i,n,m
        size=i*n
        assert m==(size+3)//4 and m>=8
        cap=np.maximum(np.column_stack([obs['ram'],obs['ssd']]),1.e-12)
        need=np.column_stack((obs['r'],obs['s']))
        pinned=obs.get('pinned',np.zeros_like(cover.x,dtype=bool)).astype(bool)
        legal=np.zeros((m,16),bool)
        group=np.zeros((m,4),np.int64)
        width=np.zeros((m,4),bool)
        change=np.zeros((m,16,4,2))
        resources=np.zeros((m,4,4))
        frequency=np.zeros((m,2,4))
        codes=[]
        avail=np.zeros((m,3,size),bool)
        free=np.ones(size,bool)
        checkpoints=[j*m//8 for j in range(8)]
        self.snapshots=[]
        for t,(g,code) in enumerate(trace['groups']):
            if t in checkpoints:
                self.snapshots.append(cover.x.copy())
            w=len(g)
            width[t,:w]=True
            group[t,:w]=g
            codes.append(code)
            legal[t]=cover.mask(g)
            for slot,pos in enumerate(g):
                free[pos]=False
                if slot<w-1:
                    avail[t,slot]=free
            a,b=np.divmod(g,n)
            room=cover.room.T[b]/cap[b]
            debit=need[a]*(~pinned[a,b])[:,None]/cap[b]
            together=(b[:,None]==b).astype(float)
            change[t,:,:w]=room-together@(_BITS[:,:w,None]*debit)
            resources[t,:w]=np.column_stack((room,debit))
            frequency[t,0,:w]=(cover.x[a]==1).sum(1)/n
            frequency[t,1,:w]=(cover.x[a]==-1).sum(1)/n
            cover.commit(g,code)
        self.x=cover.x.copy()
        def as_tensor(x):
            return torch.as_tensor(x,device=device)
        self.idx=as_tensor(group)
        self.r,self.c=self.idx//n,self.idx%n
        self.batch=torch.arange(m,device=device)
        self.segment=as_tensor(np.searchsorted(checkpoints,np.arange(m),'right')-1).long()
        self.codes=as_tensor(np.asarray(codes,np.int64))
        self.width=as_tensor(width)
        self.avail=as_tensor(avail)
        self.legal=as_tensor(legal)
        self.resources=as_tensor(resources)
        self.changes=as_tensor(change.reshape(m,16,8))
        self.bits=as_tensor(_BITS[None]*width[:,None,:])
        self.sign=as_tensor((2*_BITS[None]-1)*width[:,None,:])[...,None]
        self.summary=as_tensor(np.concatenate([resources[:,:,:2].reshape(m,8),frequency.reshape(m,8)],1))
        self.z=as_tensor(trace['noise'])
        row,col=_relations(obs,i,n)
        self.row=row.to(device)[self.r[:,:3]].cumsum(1)
        self.col=col.to(device)[self.c[:,:3]].cumsum(1)
        self.scale=torch.arange(1,4,device=device,dtype=torch.float64).view(1,3,1)
        self.starts=checkpoints+[m]

    def encode(self,features):
        return torch.stack([features(x).reshape(-1,64).detach().to(self.z) for x in self.snapshots])

    def replay(self,actor,h):
        i,n,m=self.i,self.n,self.m
        b=self.batch
        selected=h[self.segment[:,None],self.idx]
        q,key,feature,off,on=actor.elements(h).tanh().split((32,32,32,16,16),dim=-1)
        def take(t):
            return t[self.segment[:,None],self.idx]
        picked=self.bits[b,self.codes].bool()
        write=torch.where(picked[...,None],take(on),take(off))*self.width[...,None]
        def memory(ind,total,norm):
            updates=write.new_zeros(m,total,16).scatter_add(1,ind[...,None].expand(-1,-1,16),write/norm**.5)
            return F.pad(updates[:-1].cumsum(0),(0,0,0,0,1,0))
        sm=memory(self.r,i,n)
        nm=memory(self.c,n,i)
        mem=torch.cat([sm[b[:,None],self.r],nm[b[:,None],self.c]],-1)
        local=actor.local(torch.cat([take(feature),mem,self.resources],2)).tanh()
        common=torch.cat((self.bits,self.changes),-1)
        action=torch.cat(((self.sign*local[:,None]).flatten(2),common),2)
        value_input=torch.cat(((self.sign*selected[:,None]).flatten(2),common,
                              self.summary[:,None].expand(-1,16,-1)),2)
        value=actor.value(value_input).detach()
        hidden=actor.init_hidden(torch.cat((h[0].mean(0),self.z))).tanh()
        cell=actor.gru
        seq=action[b,self.codes][:-1,None]
        out,_=torch._VF.gru(seq,hidden.view(1,1,128),
            [cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh],True,1,0.,False,False,False)
        state=torch.cat([hidden[None],out[:,0]],0)
        context,control=actor.context(torch.cat((state,self.z.expand(m,-1)),1)).chunk(2,-1)
        scores=actor.policy(torch.cat((action,control[:,None].expand(-1,16,-1),value),2)).squeeze(-1)
        pattern=scores.masked_fill(~self.legal,-torch.inf).log_softmax(-1)
        partial=(take(q)[:,:3]+mem[:,:3]).cumsum(1)+context[:,None]
        vector=(partial/self.scale+actor.slot.weight).tanh()
        rw,cw=actor.relation(vector).chunk(2,-1)
        row=(self.row*rw[:,:,None]).sum(-1)/self.scale+vector[:,:,:16]@sm.transpose(1,2)/4
        col=(self.col*cw[:,:,None]).sum(-1)/self.scale+vector[:,:,16:]@nm.transpose(1,2)/4
        # Segments can differ by one group. Never expand the entire key bank per query.
        logits=torch.cat([vector[a:z].reshape(-1,32)@key[u].T
                       for u,(a,z) in enumerate(zip(self.starts,self.starts[1:]))]).view(m,3,i,n)
        logits=(logits/32**.5+row[:,:,:,None]+col[:,:,None,:]).flatten(2)
        # Padded slots have no probability factor. Give them one safe dummy category.
        mask=self.avail.clone()
        mask[:,:,0] |= ~self.width[:,1:]
        pointers=logits.masked_fill(~mask,-torch.inf).log_softmax(-1)
        chosen=pointers.gather(2,self.idx[:,1:,None]).squeeze(-1)
        logp=chosen.sum(1)+pattern[b,self.codes]
        factors=torch.cat((pointers.flatten(1),pattern),1)
        support=torch.cat((self.avail.flatten(1),self.legal),1)
        return logp,factors.masked_select(support)
