"""Independent enumeration over 512 matrices, plus deliberately wrong gradients."""
import torch

from agents.deployment.policy165 import Policy
from training.credit169 import performance, vector
from network165 import observation
from reference165 import Reference
from training.verify168 import emit
from training.kernel164 import frozen_oracle


def error(a,b):
    a,b = a.detach(),b.detach()
    diff = (a-b).abs()
    return [float(diff.max()),float((diff/b.abs().clamp_min(1e-15)).max()),
            float(diff.norm()/b.norm().clamp_min(1e-15))]


def compare(a,b,atol=1e-10,rtol=1e-10,relative=False):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    e = error(a,b)
    if relative and e[2]>=1e-8:
        raise AssertionError(e)
    return e


def enumerate_credit(lib):
    frozen_oracle()
    torch.manual_seed(16901)
    p = Policy(lib.Kernel(16901,True)).eval()
    params = tuple(p.parameters())
    prior = [t.detach().clone() for t in params]
    ref = Reference(p.kernel.catalog())
    sc = p.actor(observation(p.actor,16901))
    observed,oracle,groups,identity,correct,resource = [],[],[],[],[],[]
    conditional = posterior = gate_error = 0.
    for i,(xs,logs) in enumerate(ref.exhaustive(p.actor,sc)):
        batch = [p.score(sc,action=x) for x in xs]
        r = torch.stack([b.logs for b in batch])
        q = logs[:,2].detach().exp()
        score = vector(q@r[:,2],(sc.gate,sc.a,sc.psi,*(b.phi for b in batch)),True)
        # Each X has an identical phi function at fixed Y. Sum those partial
        # derivatives before comparing the conditional expectation to zero.
        size = batch[0].phi.numel()
        rest = len(batch)*size
        joint = torch.cat((score[:-rest],score[-rest:].reshape(len(batch),size).sum(0)))
        conditional = max(conditional,float(joint.abs().max()))
        bids = torch.stack([x[0,0].double()-.8*x[1,1]+.4*x[0,2] for x in xs])
        identity.extend(bids-(q@bids))
        for b,x in zip(batch,xs):
            d = b.gamma-b.xi
            gate = torch.autograd.grad(b.logs[2],sc.gate,retain_graph=True)[0]
            gate_error = max(gate_error,float((gate-d).abs().max()))
            posterior = max(posterior,float(d.abs().max()))
            correct.append(d)
            resource.append(float(x[:,0].sum()+.31*x.sum()))
            groups.append(i)
        observed.append(r)
        oracle.append(logs)
    logs,true = torch.cat(observed),torch.cat(oracle)
    assert logs.shape==(174,3) and len(oracle)==70
    prob = true[:,0].exp()
    w = prob.detach()
    assert abs(float(w.sum())-1)<1e-12
    mean = vector(w@logs[:,1],params,True)
    assert float(mean.abs().max())<1e-10 and conditional<1e-10
    assert posterior>1e-8 and gate_error<1e-10
    emit("ENUM",matrices=512,legal=len(groups),resources=len(oracle),mass=float(w.sum()),
         logs=compare(logs,true),gate_error=gate_error,posterior=posterior,
         expected_Y=float(mean.abs().max()),conditional_B=conditional)
    y,b = torch.tensor(resource),torch.stack(identity)
    group = torch.tensor(groups)
    for name,g in (("resource",y),("identity",b),("interaction",y*b+.3*y)):
        direct = vector(prob@g,params,True)
        assert direct.norm()>1e-8
        for a,c in ((0.,0.),(1.37,-.54),(-.9,2.1)):
            base = torch.stack((torch.full_like(g,a),c*torch.cos(group.double())),1)
            adv = g[:,None]-base
            estimate = -w@performance(logs,adv)
            got = vector(estimate,params,True)
            err = compare(got,direct,2e-10,2e-9,True)
            emit("EXPECT",reward=name,baseline=[a,c],error=err,norm=float(direct.norm()))
        if name=="resource":
            assert vector(w@(g*logs[:,2]),params,True).abs().max()<1e-10
        if name=="interaction":
            leak = vector(estimate-w@(b*logs[:,2]),params,True)
            twice = vector(estimate+w@(g*logs[:,0]),params,True)
            # At the gate the component conditional derivative is zero.
            # Omitting the mixture correction therefore drops this entire term.
            missing = ((w*adv[:,1])@torch.stack(correct)).norm()
            bad = [float(missing),float((leak-direct).norm()),float((twice-direct).norm())]
            emit("NEGATIVE",omit_posterior_bad_B_repeat=bad)
            assert min(bad)>1e-10
    assert all(torch.equal(t,u) for t,u in zip(prior,params))
