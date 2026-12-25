"""Independent identities before the two formal arms. No training data reused."""
from copy import deepcopy
import torch
from agents.deployment.value169 import CalibratedCritic,values,value_loss,remaining_bound
from training.credit169 import performance,advantage
from training.optimizer170 import proposal
from training.live168 import digest
from training.live166 import targets,CELL
from types import SimpleNamespace
import numpy as np

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(171)
v=CalibratedCritic()
sample=[dict(kind="initial",cost=t,f=1) for t in (84,86,88,90)]
v.calibrate(sample)
h=(torch.randn(22,32,128),torch.zeros(32,2),torch.tensor([0.,0.,1.]),torch.zeros(8),torch.zeros(104,2))
y=torch.zeros(7,32,dtype=torch.long)
raw=torch.stack([v(h),v(h,y)])
est=values(raw)
torch.testing.assert_close(est,torch.tensor([[87.,.9],[87.,.9]]),atol=1e-12,rtol=0.)
value_loss(raw,torch.tensor([88.,1.]))[1].sum().backward()
assert v.conditional.weight.grad.norm()>0 and v.cost.weight.grad.norm()==0
try:v.calibrate(sample)
except ValueError:pass
else:raise AssertionError("double calibration")
print("ANCHOR",est.tolist(),float(v.conditional.weight.grad.norm()))
for i in range(168):
    a=30*i/168
    H=remaining_bound(torch.tensor([a/30,0.,1-i/168]))
    assert abs(float(H)-(30*(1+2/(1+i/168))-a))<1e-11
    nxt=remaining_bound(torch.tensor([(a+.1)/30,0.,1-(i+1)/168]))
    assert .1+nxt<=H

# Finite product distribution, with shared parameter across p and q.
u=torch.tensor([.3,-.1,.4],requires_grad=True)
lp=torch.stack([u[0],-u[0]]).log_softmax(0)
lq=torch.stack([u[1:]+u[0],-u[1:]-u[0]],1).log_softmax(1)
l=lp[:,None]+lq
loss=0.
obj=0.
for i in range(2):
    for j in range(2):
        t=torch.tensor([[2.,0.],[15.,0.],[78.,1.],[89.,1.]][2*i+j])
        old=torch.tensor([[50.,.5],[12.+70*i,.1+.8*i]])
        prob=l[i,j].exp()
        obj-=prob*(t[0]+2*t[1])
        loss+=prob.detach()*performance(torch.stack([l[i,j],lp[i],lq[i,j]]),advantage(t,old,2))
g=torch.autograd.grad(obj,u,retain_graph=True)[0]
err=float((g+torch.autograd.grad(loss,u)[0]).abs().max())
assert err<1e-10
print("EXACT_SCORE",err)
m=torch.nn.Linear(1,1,bias=False)
opt=torch.optim.Adam(m.parameters(),lr=.001,betas=(0.,.999))
sig=lambda:digest([m.state_dict(),opt.state_dict()])
before=sig()
for sign in [-1.,1.]:
    vec=torch.tensor([sign])
    p=proposal(m,opt,vec,lambda:[.01,0.,0.],.05,layers=[torch.ones(1),torch.zeros(1)],protect=True)
    assert p["accepted"]==(sign>0) and (before==sig())==(sign<0)
    print("SLOPE",p["slopes"],p["accepted"])

# Recorded near-cancellation at scene 2016612 GS22.
def boundary(t,w,z):
    d={k:np.zeros(CELL) for k in "installed flow finish live radio wire shared_wire".split()}
    d.update({k:np.zeros((22,104)) for k in ("entered","planned","suffix")})
    d.update(busy=np.zeros(136),shared=np.zeros(136))
    d["wire"][19,0]=w
    d["shared_wire"][19,0]=z
    return SimpleNamespace(report=SimpleNamespace(time=t),stop=False,values=d)
a=boundary(151200,284065338.39774776,284058910.91574717)
b=boundary(158400,304288603.4896833,304282176.0076828)
x=np.zeros(CELL)
try:targets(a,b,x)
except AssertionError as e:assert str(e)=="wire duration bounds"
else:raise AssertionError("old cancellation not reproduced")
interval=np.zeros((2,22,32))
interval[:,19,0]=20223265.09194323
labels,mask,_=targets(a,b,x,interval=interval)
assert labels[19,0,2]==1 and mask[19,0,0,2] and not mask[0,0,0,2]
interval[1,19,0]+=.01
try:targets(a,b,x,interval=interval)
except AssertionError:pass
else:raise AssertionError("bad exposure accepted")
print("INTERVAL_PASS",labels[19,0,2])
