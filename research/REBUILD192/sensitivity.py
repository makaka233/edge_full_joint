"""Freeze H2 and recompute the registered-versus-dispersed action response."""
import sys,json,numpy as np,torch
from training.agent192 import sample
from training.validate192 import get
from simulation.world192 import World,OUT,STEP
from simulation.catalog192 import provision,draw,AP
torch.set_num_threads(1)
a,f,r,_,_=get('h2_signed',48,'base')
t=OUT/'census_a';stats=[]
for i in list(range(12))+list(range(60,72)):
 with World(provision(draw('dev',i)),STEP) as w,torch.no_grad():
  p=[]
  for k in ('totals','roster'):
   with np.load(t/f'{i}_{k}.npz') as data:
    q=sample(w,a,r,data['rates'][0],None,fixed=data['paths'][:data['count'][0]])
    np.testing.assert_allclose(q.logp,data['logp'][:len(q.ids)],atol=1.e-12)
   _,v=q.replay(a)
   p.append(v.exp().numpy())
  b,c=[x.numpy() for x in a(q.z)]
  z=q.dynamic*c
  term=np.stack([np.broadcast_to(b,q.mask.shape),z[:,:,:3].sum(-1),z[:,:,3::2].sum(-1),z[:,:,4::2].sum(-1)],axis=-1)
  dif=np.abs(p[1]-p[0]).sum(1)*.5
  scales=np.sqrt((p[1][:,:,None]*(term-(p[1][:,:,None]*term).sum(1,keepdims=True))**2).sum(1))
  stats.append([i,len(dif),dif.sum(),dif.max(),*scales.mean(0)])
x=np.array(stats)
print("totals",x.sum(0));print("means",x.mean(0));print("max",x.max(0))
