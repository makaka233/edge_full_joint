"""Frozen network-to-kernel verification at tiny and production geometry."""
import math
import time
from dataclasses import replace

import torch

from agents.deployment.network165 import History
from reference165 import Reference
from agents.deployment.policy165 import Policy


def check(cond,why):
    if not cond:
        raise AssertionError(why)


def close(a,b,atol=1e-10,rtol=1e-9):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    return (a-b).abs().max().item()


def observation(net,seed):
    # Normalized deterministic stress inputs. No future data or engine step.
    gen = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape,generator=gen)
    x = rand(net.s,net.n,7)
    x[...,2] = 1
    x[...,5:] = 0  # first decision, no prior layout
    return History(x,rand(net.n,2),rand(net.e,2),rand(3))


def physical(cat,x):
    req = torch.tensor(cat["need"],dtype=torch.int64)
    caps = torch.tensor(cat["caps"],dtype=torch.int64)
    check(x.dtype==torch.uint8 and x.shape==(len(req),len(caps)),"matrix contract")
    check(x.max()<=1 and (x.sum(1)>0).all() and (x.long().T@req<=caps).all(),"physical support")


def flatten(gs):
    return torch.cat([v.reshape(-1) for v in gs])


def derivative(obj,inputs,retain=True):
    gs = torch.autograd.grad(obj,inputs,retain_graph=retain)
    v = flatten(gs)
    check(torch.isfinite(v).all(),"nonfinite adjoint")
    return v


def smoke(lib,seed):
    for toy in [True,False]:
        k=lib.Kernel(seed,toy)
        c=k.catalog()
        n=len(c["caps"])
        s=len(c["need"])
        if not toy:
            assert (s,n,len(c["bandwidth"]))==(22,32,104)
            assert sum(sum(sum(row) for row in src) for src in c["routes"])==3488
        def identity(z,y):
            return [0.] * sum(len(c["subsets"][h][c["options"][j][idx][h]])
                              for h in range(len(c["groups"])) for j,idx in enumerate(y))
        args=([0.,0.],[[0.]*(s*n)]*2,[[0.]*sum(map(len,c["options"]))]*2,identity)
        r=k.call(*args,None,seed,False)
        assert r["x"]==k.call(*args,None,seed,True)["x"]
        assert r["logs"]==k.call(*args,r["x"],seed,False)["logs"]
        assert len(r["jac"])==3 and len(r["x"])==s*n
        print("binding",s,n,"log_pi",r["logs"][0],flush=True)


def basic(pol,h,seed):
    net = pol.actor
    cat = pol.kernel.catalog()
    sc = net(h)
    check(sc.a.shape==(2,net.s,net.n) and sc.hidden.shape==(2,net.s,net.n,128),"head shape")
    check((sc.forecast[~net.feasible][:,4:]==0).all(),"impossible event forecast")
    r = pol.score(sc,seed=seed)
    physical(cat,r.x)
    check(torch.equal(r.x,pol.infer(h,seed)),"sample vs inference")
    repeat = pol(h,action=r.x)
    close(r.logs,repeat.logs,1e-12,0)
    close(r.logs[0],r.logs[1:].sum())
    check(not r.entropy.requires_grad,"entropy diagnostic leak")
    check(not r.x.requires_grad and r.y==repeat.y,"action identity")
    params = tuple(net.parameters())
    total = derivative(r.logs[0],params)
    err = close(total,derivative(r.logs[1]+r.logs[2],params))
    close(total,derivative(repeat.logs[0],params))
    with torch.no_grad():
        for invalid in [torch.zeros_like(r.x),torch.ones_like(r.x),r.x.double()+.01]:
            try:
                pol.score(sc,action=invalid)
            except ValueError:
                continue
            raise AssertionError("invalid action accepted")
    print("full basic" if net.s==22 else "toy basic","parameters",total.numel(),
          "logpi",r.logs[0].item(),"replicas",r.x.sum().item(),"split_max_abs",err,flush=True)
    return r.x


def exhaustive_check(pol,h):
    ref = Reference(pol.kernel.catalog())
    net = pol.actor
    sc = net(h)
    params = tuple(net.parameters())
    predicted,actual,entropy,utility,means,offsets = [],[],[],[],[],[]
    for xs,logs in ref.exhaustive(net,sc):
        # One conditional mean per Y, held fixed in the score surrogate.
        rewards = [x.double().sum()+.9*x[0,0]*x[2,1]-.85*x[1,1]*x[2,2]
                   +.4*(x[0,0]!=x[1,1]).double() for x in xs]
        mean = logs[:,2].detach().exp()@torch.stack(rewards)
        offsets.append((len(actual),len(xs)))
        for x,reward in zip(xs,rewards):
            rec = pol.score(sc,action=x)
            actual.append(rec.logs)
            entropy.append(rec.entropy)
            utility.append(reward)
            means.append(mean)
        predicted.append(logs)
    target = torch.cat(predicted)
    native = torch.stack(actual)
    err = close(native,target,1e-11,0.)
    p = target[:,0].exp()
    close(p.sum(),p.new_tensor(1.),1e-12,0.)
    G = torch.stack(utility)
    J = p@G
    H = -(p[:,None]*target).sum(0)
    close(p.detach()@torch.stack(entropy),H.detach(),1e-11,0.)
    close(H[0],H[1]+H[2])
    w = native[:,0].detach().exp()
    # No derivative through sampling probabilities, baselines, or log coefficients.
    policy = w@((G-J.detach())*native[:,1]+(G-torch.stack(means))*native[:,2])
    scores = [policy, -(w*(1+native[:,0].detach()))@native[:,0],
              -(w*(1+native[:,1].detach()))@native[:,1],
              -(w*native[:,2].detach())@native[:,0]]
    errs = []
    for loss,surrogate in zip([J,*H],scores):
        true = derivative(loss,params)
        check(true.norm()>1.e-7,"vacuous exact gradient")
        errs.append(close(true,derivative(surrogate,params),2e-10,2e-9))
    first,length = max(offsets,key=lambda v:v[1])
    q = target[first:first+length,2].exp()
    conditional = native[first:first+length,2]
    local = -(conditional.detach().exp()*(1+conditional.detach()))@conditional
    loc_err = close(derivative(-(q*q.log()).sum(),params),derivative(local,params))
    mean_err = derivative(w@native[:,0],params).abs().max().item()
    check(mean_err<1.e-10,"nonzero expected score")
    print("toy exact actions=174 Y=70 mass=%.12g log_err=%.4g J=%.10g H=%.10g" %
          (p.sum().item(),err,J.item(),H[0].item()),flush=True)
    print("toy parameter_max_abs J=%.4g H=%.4g HY=%.4g HB=%.4g local_HB=%.4g E_score=%.4g" %
          (*errs,loc_err,mean_err),flush=True)


def compare_full(pol,h,x):
    net = pol.actor
    h = History(*(t.detach().requires_grad_() for t in (h.cells,h.nodes,h.links,h.clock)))
    sc = net(h)
    r = pol.score(sc,action=x)
    ref = Reference(pol.kernel.catalog())
    # Recompute identity outputs from the fixed, independently encoded counts.
    phi = net.phi(sc,ref.encode(x))
    close(r.phi,phi)
    oracle,xi,gamma = ref.dense(sc,x,r.y,phi)
    err = close(r.logs,oracle,2e-10,0.)
    posterior = max(close(xi,r.xi),close(gamma,r.gamma))
    check((gamma-xi).abs().max()>1e-7,"posterior correction inactive")
    gate_b = derivative(r.logs[2],[sc.gate])
    close(gate_b,gamma-xi)
    print("full independent log_err=%.5g posterior_err=%.5g omitted_term_err=%.6g" %
          (err,posterior,gate_b.abs().max().item()),flush=True)
    params = tuple(net.parameters())
    obs = (h.cells,h.nodes,h.links,h.clock)
    def parts(t,ident):
        inp = (sc.gate,sc.a,sc.psi,ident,*params,*obs)
        raw = torch.autograd.grad(t,inp,retain_graph=True)
        return flatten(raw[:4]),flatten(raw[4:-4]),flatten(raw[-4:])

    for name,w in (("X",[1,0,0]),("Y",[0,1,0]),("B",[0,0,1]),("weighted",[0,.37,-1.13])):
        weight = r.logs.new_tensor(w)
        a = parts(r.logs@weight,r.phi)
        b = parts(oracle@weight,phi)
        errors = [close(v,u,2.e-9,2.e-9) for v,u in zip(a,b)]
        rel = ((a[1]-b[1]).norm()/b[1].norm()).item()
        check(math.isfinite(rel) and rel<1e-8,"relative parameter error")
        print("grad %s heads=%.5g parameters=%.5g history=%.5g relative_L2=%.5g" %
              (name,*errors,rel),flush=True)
    score = derivative(r.logs[0],params)
    close(derivative(r.entropy_surrogate(),params),-(1+r.logs[0].item())*score,1e-9,1e-9)
    da = torch.autograd.grad(r.logs[0],sc.a,retain_graph=True)[0]
    check((da[:,~net.feasible]==0).all(),"forced-zero position derivative")
    # Check transmission of a remote perturbation, not learned causality.
    i,j = net.feasible.nonzero()[0].tolist()
    cells,links = torch.autograd.grad(sc.a[0,i,j],(h.cells,h.links))
    remote = (net.stage[:,:8].argmax(1)!=net.stage[i,:8].argmax())[:,None]
    remote = remote & (torch.arange(net.n)!=j)[None,:]
    remote_norm = cells[remote].norm().item()
    link_norm = links.norm().item()
    check(remote_norm>1.e-10 and link_norm>1.e-10,"disconnected context")
    print("full positions forced_zero=%d nonzero_adjoints=%d remote_L2=%.6g links_L2=%.6g" %
          ((~net.feasible).sum(),torch.count_nonzero(da),remote_norm,link_norm),flush=True)


def finite_differences(pol,h,x):
    # Independent parameter perturbations, exact same history and X on both sides.
    params = dict(pol.named_parameters())
    weights = torch.tensor([0.,.37,-1.13])
    f = pol(h,action=x).logs @ weights
    grads = dict(zip(params,torch.autograd.grad(f,tuple(params.values()))))
    blocks = ["encode","layers.0","layers.1","layers.2","norm","predict","fuse","components",
              "gate","position","resource","y_embed","identity"]
    worst = 0.
    seen = set()
    with torch.no_grad():
        for group in blocks:
            prefix = "actor."+group
            keys = [k for k in params if k==prefix or k.startswith(prefix+".")]
            seen.update(keys)
            norm = flatten([grads[k] for k in keys]).norm().item()
            check(norm>1e-8 and math.isfinite(norm),"inactive block "+group)
            # Signed, bounded direction with nonvanishing first derivative.
            scale = sum(params[k].numel() for k in keys)**-.5
            vec = {k:grads[k].sign()*scale for k in keys}
            analytic = sum((grads[k]*vec[k]).sum().item() for k in keys)

            def shifted(e):
                alt = {k:params[k]+e*vec[k] for k in keys}
                rec = torch.func.functional_call(pol,alt,(h,),dict(action=x))
                check(torch.equal(rec.x,x),"action changed under finite difference")
                return (rec.logs@weights).item()

            eps = 3.e-5
            fd = (shifted(eps)-shifted(-eps))/(2*eps)
            err = abs(fd-analytic)
            worst = max(worst,err)
            print("FD %s grad_L2=%.6g analytic=%.9g FD=%.9g err=%.4g" %
                  (group,norm,analytic,fd,err),flush=True)
            check(err<2.e-7+2.e-6*abs(analytic),"FD "+group)
    check(seen==set(params),"untested parameter block")
    print("full FD groups=%d max_abs=%.5g" % (len(blocks),worst),flush=True)


def fingerprints(pol,seed):
    from hashlib import sha256
    import json
    cat = pol.kernel.catalog()

    def digest(d):
        return sha256(json.dumps(d,separators=(",",":")).encode()).hexdigest()[:16]

    print("full profile seed",seed,"caps",digest(cat["caps"]),"first_frame",
          digest([cat["nodes"],cat["stages"]]),"routes",digest(cat["routes"]),
          "parameters",sha256(flatten(tuple(pol.parameters())).detach().numpy().tobytes()).hexdigest()[:16],
          flush=True)


def version_guard(lib,seed):
    # Small disposable networks only. No optimizer, data collection or update.
    a = Policy(lib.Kernel(seed,True))
    b = Policy(lib.Kernel(seed,True))
    sc = a.actor(observation(a.actor,seed+1))
    with torch.no_grad():
        p = next(a.parameters())
        p.copy_(p)  # same value, new tensor version
    for instance in (a,b):
        try:
            instance.score(sc,seed=seed)
        except ValueError as exc:
            check("stale scores" in str(exc),"unexpected stale score error")
        else:
            raise AssertionError("version mismatch accepted")
    print("full version_guard cross_actor=blocked changed_version=blocked",flush=True)


def mixed_precision(lib,seed):
    # Independent initialization, node permutation and observable history.
    torch.manual_seed(seed)
    pol = Policy(lib.Kernel(seed,False)).float()
    initial = flatten(tuple(pol.parameters())).detach().clone()
    net = pol.actor
    h0 = observation(net,seed+1)
    h = History(*(t.float() for t in (h0.cells,h0.nodes,h0.links,h0.clock)))
    x = pol.infer(h,seed+2)
    h.cells[...,5] = x
    h.cells[...,6] = 1
    sc = net(h)
    r = pol.score(sc,seed=seed+3)
    physical(pol.kernel.catalog(),r.x)
    check(torch.equal(r.x,pol.infer(h,seed+3)),"mixed sample")
    close(r.logs,pol(h,action=r.x).logs)
    # The same FP32 head outputs promoted to FP64 in both probability paths.
    promoted = replace(sc,a=sc.a.double(),psi=sc.psi.double(),gate=sc.gate.double())
    oracle,_,_ = Reference(pol.kernel.catalog()).dense(promoted,r.x,r.y,r.phi.double())
    err = close(oracle,r.logs,2e-10,0.)
    v = r.logs.new_tensor([0.,.37,-1.13])
    params = tuple(net.parameters())
    grad = derivative(r.logs@v,params)
    target = derivative(oracle@v,params)
    ge = close(grad,target,1e-5,1e-5)
    rel = ((grad-target).norm()/target.norm()).item()
    check(rel<2.e-6,"mixed precision relative gradient")
    check(torch.equal(initial,flatten(params)),"mixed precision network changed")
    print("full FP32_network_FP64_kernel seed=%d log_err=%.5g parameter_abs=%.5g relative_L2=%.5g" %
          (seed,err,ge,rel),flush=True)


def batch_check(pol,h,x,seed):
    # No retained native model. Distinct calls share only neural parameters.
    params = tuple(pol.parameters())
    weights = torch.tensor([[.3,-.8],[-.2,.4],[.9,.6],[-.7,-.5]])
    states = []
    for i in range(4):
        state = observation(pol.actor,seed+30+i)
        state.cells[...,5] = x
        state.cells[...,6] = 1
        states.append(state)
    records = [pol(state,seed=seed+40+i) for i,state in enumerate(states)]
    for r in records:
        physical(pol.kernel.catalog(),r.x)
    avg = sum(r.logs[1:]@w for r,w in zip(records,weights))/len(states)
    together = derivative(avg,params,retain=False)
    separate = torch.zeros_like(together)
    for obs,r,w in zip(states,records,weights):
        fixed = pol(obs,action=r.x)
        close(r.logs,fixed.logs)
        separate += derivative(fixed.logs[1:]@w,params,retain=False)/len(states)
    err = close(together,separate,1.e-10,1.e-9)
    print("full shared_network histories=4 batch_vs_replay_grad=%.5g" % err,flush=True)


def timings(pol,h,seed):
    # Short, single-process measurements. No reference DP, update or simulation.
    from statistics import median
    params = tuple(pol.parameters())
    for mode in ("inference","sample_and_grad"):
        values = []
        for k in range(9):
            start = time.perf_counter()
            if mode=="inference":
                x = pol.infer(h,seed+80+k)
            else:
                r = pol(h,seed=seed+80+k)
                torch.autograd.grad(.37*r.logs[1]-1.13*r.logs[2],params)
                x = r.x
            elapsed = (time.perf_counter()-start)*1000
            physical(pol.kernel.catalog(),x)
            if k>=2:
                values.append(elapsed)
        print("full timing",mode,"n=7 median_ms=%.4f" % median(values),
              "raw_ms",*[round(v,4) for v in values],flush=True)


def run(lib,seed):
    if not __debug__:
        raise RuntimeError("verification requires assertions enabled")
    smoke(lib,seed)
    for toy in [True,False]:
        torch.manual_seed(seed)
        pol = Policy(lib.Kernel(seed,toy))
        h = observation(pol.actor,seed+1)
        param0 = flatten(tuple(pol.parameters())).detach().clone()
        x = basic(pol,h,seed+100)
        if toy:
            exhaustive_check(pol,h)
        else:
            fingerprints(pol,seed)
            compare_full(pol,h,x)
            finite_differences(pol,h,x)
            batch_check(pol,h,x,seed)
            timings(pol,h,seed)
        check(torch.equal(param0,flatten(tuple(pol.parameters()))),"network changed during verification")
        check(all(p.grad is None for p in pol.parameters()),"persistent parameter grads")
    version_guard(lib,seed)
    mixed_precision(lib,(seed+1)%2**32)
