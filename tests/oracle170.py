"""Independent latent enumeration and adversarial optimizer branches."""
import math
import torch

from agents.deployment.policy165 import Policy
from training.ledger168 import Ledger
from training.live168 import digest
from training.optimizer170 import controls,limit_entropy,stats,divergence,flat,proposal
from training.trainer170 import phase
from network165 import observation
from reference165 import Reference


@torch.no_grad()
def enumerate_kl(lib):
    torch.manual_seed(17001)
    p,q = [Policy(lib.Kernel(17001,True)).eval() for _ in range(2)]
    r = Reference(p.kernel.catalog())
    h = observation(p.actor,17001)
    s,t = p.actor(h),q.actor(h)
    groups = [(r.encode(xs[0]),xs) for xs,_ in r.exhaustive(p.actor,s)]

    def independent(net,sc):
        f = r.energies(sc)
        energies = torch.stack([sum(a[:,k] for a,k in zip(f,y)) for y,_ in groups])
        yz = sc.gate.log_softmax(0)+energies.log_softmax(0)
        result = []
        for row,(y,xs) in zip(yz,groups):
            u = 0.
            for _,j,ids,masks,v in r.identities(sc,y,net.phi(sc,y)):
                u = u+v[:,[masks.index(r.bit(x,ids,j)) for x in xs]]
            result.append(row[:,None]+u.log_softmax(1))
        return yz,result

    a,u = independent(p.actor,s)
    b,v = independent(q.actor,t)
    kl = lambda x,y: float((x.exp()*(x-y)).sum())
    exact = kl(torch.cat(u,1),torch.cat(v,1))
    visible = kl(torch.cat(u,1).logsumexp(0),torch.cat(v,1).logsumexp(0))
    observed = count_err = local = 0.
    for i,(y,xs) in enumerate(groups):
        old = stats(p,s,y,p.actor.phi(s,y))
        new = stats(q,t,y,q.actor.phi(t,y))
        parts = divergence(old,new)
        fixed = kl(a,b)+sum(float(a[i].softmax(0)[z])*kl(
            u[i][z]-a[i,z],v[i][z]-b[i,z]) for z in range(2))
        local = max(local,abs(fixed-sum(parts)))
        observed += sum(parts)*float(a[i].exp().sum())
        dy,db = p.kernel.support(y,True)
        count_err = max(count_err,abs(dy-math.log(70)),abs(db-math.log(len(xs))))
    print("ENUM",len(groups),sum(len(xs) for _,xs in groups),exact,observed,visible,
          "abs",abs(exact-observed),"relative",abs(exact-observed)/exact,"local",local,"counts",count_err)
    assert visible<=exact+1e-12 and max(abs(exact-observed),local,count_err)<1e-10


def branches():
    h = dict(reference=[1.,1.],history=[[.49,.50]]*7,active=[False,False])
    assert controls(h)==[False,False]
    h["history"].append([.49,.50])
    h["active"] = controls(h)
    assert h["active"]==[True,False]
    h["history"] = [[.59,.49]]*8
    assert controls(h)==[True,True]
    h["history"] = [[.60,1.5]]*8
    assert controls(h)==[False,False]
    z = torch.zeros(3)
    assert not limit_entropy(z,z+2,True).any()
    assert abs(float(limit_entropy(z+1,z+2,True).norm()/(z+1).norm())-.05)<1e-14
    m = torch.nn.Linear(2,1)
    opt = torch.optim.Adam(m.parameters(),lr=1e-4,foreach=False)
    g = torch.ones_like(flat(m))
    proposal(m,opt,g,lambda:[.01,0.,0.],.05)
    orig = flat(m)
    it = iter([.3,.1,.04])
    a = proposal(m,opt,g,lambda:[next(it),0.,0.],.05)
    assert a["accepted"] and a["halves"]==2 and abs(a["move"]*4-a["candidate"])<1e-14
    assert {int(x["step"]) for x in opt.state.values()}=={2}
    stamp = lambda:digest([m.state_dict(),opt.state_dict()])
    before = stamp()
    b = proposal(m,opt,-g,lambda:[.06,0.,0.],.05)
    assert not b["accepted"] and b["halves"]==3 and stamp()==before
    c = proposal(m,opt,-g,lambda:[math.nan,0.,0.],.05)
    assert not c["accepted"] and stamp()==before
    print("ADAM",a,b,c,"rollback",before,stamp())
    m = dict(online=20,batches=21,calibrations=0)
    cfg = dict(online=21,interval=21)
    assert phase(m,cfg)=="online"
    m["online"] += 1
    assert phase(m,cfg)=="calibration"
    m["calibrations"] += 1
    assert phase(m,cfg)=="complete"
    for reason in (0,3):
        book = Ledger.fragment("test",168,168,100.,1)
        book.begin(168,"X")
        T = 168*7200
        assert book.post(168,"X",T-7200,100.,T,200.,2,1,0,False) is None
        row = book.post(168,"X",T,200.,T+1,201.,2,int(bool(reason)),reason,not reason)
        assert row["tail"] and row["terminal"] and row["f"]==int(bool(reason))
        assert not book.cut()["bootstrap"]
    print("BOUNDARIES 20/21, 168+tail normal/dual, entropy 7/8, 50/60, zero main, cap passed")
