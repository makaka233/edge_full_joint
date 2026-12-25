"""One Adam proposal, original-history empirical extended KL, atomic rollback."""
from copy import deepcopy
from time import perf_counter as clock
import math

import torch
from training.credit169 import check, history, vector, batch
from training.live168 import digest


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def step(model,opt,gradient):
    check(torch.isfinite(gradient).all(),"invalid Adam input")
    opt.zero_grad(set_to_none=True)
    pos = 0
    for p in model.parameters():
        p.grad = gradient[pos:pos+p.numel()].view_as(p).clone()
        pos += p.numel()
    check(pos==gradient.numel(),"gradient length")
    opt.step()
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def stats(policy,sc,y,phi):
    policy.actor.require_current(sc)
    la = sc.gate.log_softmax(0)
    terms,ly = [],[]
    for z in range(2):
        lp,p,q = policy.kernel.statistics(y,sc.a[z].flatten().tolist(),
                                          sc.psi[z].tolist(),phi[z].tolist())
        terms.append(tuple((lz,torch.tensor(f),torch.tensor(m)) for lz,f,m in (p,q)))
        ly.append(lp)
    return la,(la+torch.tensor(ly)).softmax(0),terms


def divergence(old,new):
    la,xi,terms = old
    lb,_,other = new
    result = [float(la.exp()@(la-lb)),0.,0.]
    for z in range(2):
        for k,weight in enumerate((la.exp()[z],xi[z])):
            a,f,m = terms[z][k]
            b,g,_ = other[z][k]
            result[k+1] += float(weight*(b-a+m@(f-g)))
    return result


@torch.no_grad()
def empirical(rows):
    vals = []
    for policy,d,old in rows:
        sc = policy.encode(history(d))
        y = d["y"]
        # Y was verified against the installed X by credit169.replay. The
        # conditional KL integrates over B. Never sample a candidate X.
        vals.append(divergence(old,stats(policy,sc,y,policy.actor.phi(sc,y))))
    return torch.tensor(vals).mean(0).tolist()


@torch.no_grad()
def proposal(model,opt,ascent,evaluate,limit,*,layers=None,protect=False):
    before = deepcopy(model.state_dict())
    prior = deepcopy(opt.state_dict())
    initial = flat(model)
    log = dict(accepted=False,trials=[],halves=0,move=0.,candidate=None,reason="zero direction")
    if not ascent.norm():
        return log
    try:
        step(model,opt,-ascent)
        delta = flat(model)-initial
        if not math.isfinite(float(delta.norm())) or not all(
                torch.isfinite(t).all() for st in opt.state.values() for t in st.values()
                if torch.is_tensor(t)):
            log["reason"] = "nonfinite candidate"
            return log
        log["candidate"] = float(delta.norm())
        for i in range(4):
            log["halves"] = i
            if i:
                at = 0
                for p in model.parameters():
                    end = at+p.numel()
                    p.copy_((initial[at:end]+delta[at:end]/2**i).view_as(p))
                    at = end
            if layers is not None:
                actual=flat(model)-initial
                slopes=[float(g@actual) for g in layers]
                log["slopes"]=slopes
                log["alignment"]=sum(slopes)/max(1.e-30,float(actual.norm()*sum(layers).norm()))
                if protect and not sum(slopes)>0:
                    log["reason"]="nonpositive main slope"
                    return log
            t = clock()
            try:
                parts = evaluate()
            except (ValueError,RuntimeError,FloatingPointError) as e:
                log["reason"] = "candidate evaluation: "+str(e)
                return log
            total = sum(parts)
            if not math.isfinite(total) or min(parts)<-1e-8:
                log["reason"] = "invalid KL"
                return log
            log["trials"].append(dict(parts=parts,kl=total,seconds=clock()-t))
            if total<=limit:
                move = float((flat(model)-initial).norm())
                if move:
                    log.update(accepted=True,move=move,reason="accepted")
                return log
        log["reason"] = "KL limit"
        return log
    finally:
        if not log["accepted"]:
            model.load_state_dict(before)
            opt.load_state_dict(prior)
            opt.zero_grad(set_to_none=True)
            check(digest(model.state_dict())==digest(before)
                  and digest(opt.state_dict())==digest(prior),"rollback failed")


def controls(state):
    if len(state["history"])<8:
        return [False,False]
    result = []
    for k,ref in enumerate(state["reference"]):
        xs = [a[k] for a in state["history"]]
        if ref is None or None in xs:
            result.append(False)
        else:
            result.append(sum(xs)/8 < ref*(.60 if state["active"][k] else .50))
    return result


def limit_entropy(main,v,enabled):
    n = float(v.norm())
    check(math.isfinite(n),"entropy direction")
    return v*min(1.,.05*float(main.norm())/n) if enabled and n else torch.zeros_like(v)


def gradients(windows,critic,enabled,active,*,return_layers=False):
    policy = windows[0].policy
    pars = tuple(policy.parameters())
    budget = 4 if windows[0].full else 32
    check(not set(map(id,pars)).intersection(map(id,critic.parameters())),"shared Critic")
    rows,details,dy = [],[],{}
    layer = [vector(None,pars) for _ in range(2)]
    entropy = [torch.zeros_like(g) for g in layer]
    channel = torch.zeros(4)
    parts = torch.zeros(2)
    ratios = [[],[]]

    def inspect(w,i,r,counts):
        sample = w.samples[i]
        rec,adv = r["record"],r["adv"]
        old = stats(w.policy,r["sc"],rec.y,rec.phi)
        torch.testing.assert_close(old[1],rec.xi,atol=1e-10,rtol=1e-10)
        rows.append((w.policy,sample.decision,old))
        a,b = w.policy.kernel.support(rec.y,w.catalog not in dy)
        den = [dy.setdefault(w.catalog,a),b]
        surprisal = (-rec.logs.detach()).tolist()
        for k,logp in enumerate(rec.logs[1:].unbind()):
            v = vector(logp,pars,True)/budget
            layer[k].add_(v*adv[k])
            if den[k]>1e-12:
                ratios[k].append(surprisal[k+1]/den[k])
                entropy[k].add_(v*((surprisal[k+1]-1)/den[k]))
        for k,x in enumerate(r["channels"]):
            if x is not None:
                channel[k] += x.detach()
        parts.add_(r["parts"].detach().mean(0)/budget)
        if not i:
            leak = torch.autograd.grad(r["critic"],pars,retain_graph=True,allow_unused=True)
            check(all(g is None for g in leak),"Critic leak")
        target = w.target[i].tolist()
        details.append(dict(action=sample.row["action"],target=target,
                            G=-target[0]-w.lam*target[1],baseline=r["old"].tolist(),
                            adv=adv.tolist(),surprisal=surprisal,D=den,
                            gate=old[0].exp().tolist()))

    t = clock()
    g = batch(windows,critic,4,enabled,inspect)
    main = g["performance_ascent"]
    recon = sum(layer)
    diff = float((main-recon).abs().max())
    rel = float((main-recon).norm()/main.norm().clamp_min(1e-15))
    check(diff<=2e-9+2e-9*float(main.abs().max()) and rel<1e-8,"gradient aggregation")
    check(g["budget"]==budget,"batch denominator")
    limited = [limit_entropy(main,v,enabled and on) for v,on in zip(entropy,active)]
    direction = g["actor_ascent"]+sum(limited)
    dc = g["critic_descent_gradient"]
    norms = lambda vectors:[float(x.norm()) for x in vectors]
    adv = torch.tensor([d["adv"] for d in details])
    offset = 0
    predict = []
    for name,p in policy.named_parameters():
        if name.startswith("actor.predict."):
            predict.append(g["auxiliary_ascent"][offset:offset+p.numel()])
        offset += p.numel()
    summary = dict(physical_predict=float(torch.cat(predict).norm()),budget=budget,loss=g["loss"],physical=g["stats"],counts=g["counts"],
                   mse=[float(x) if n else None for x,n in zip(channel,g["counts"])],
                   layer=norms(layer),entropy_raw=norms(entropy),entropy_used=norms(limited),
                   normalized=[sum(x)/len(x) if x else None for x in ratios],
                   entropy=torch.tensor([d["surprisal"] for d in details]).mean(0).tolist(),
                   adv_mean=adv.mean(0).tolist(),adv_var=adv.var(0,unbiased=False).tolist(),
                   critic_parts=parts.tolist(),actor_norm=float(direction.norm()),
                   critic_norm=float(dc.norm()),gradient_hash=digest([main,layer,entropy,
                        g["auxiliary_ascent"],direction,dc]),reconstruction=[diff,rel],
                   details=details,gradient_s=clock()-t)
    result=direction,dc,summary,rows
    return (*result,layer) if return_layers else result
