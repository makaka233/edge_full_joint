"""Zero-GS mechanism checks performed before sealing the physical budget."""
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from edge_joint.graph_placement import observe, preference
from scripts.dst_graph_d import at, decode, draw, instantiate, mature, require, seed_for


def check(seed,env,cfg,scheduler,replay):
    obs = observe(env,None,None)
    require([tuple(x.shape) for x in vars(obs).values()]==[
        (32,20),(104,5),(2,104),(28,12),(2,18),(18,1),(28,32,26),(20,)],"Graph input dimensions")
    require(list(zip(*obs.edge_index.tolist()))==[(i,j) for i,j,_ in env.w.directed]
            and list(zip(*obs.chain.tolist()))==[p for s in env.w.c.services for p in zip(s,s[1:])],"Graph edges")
    require(not obs.nodes[:,-1].any() and not obs.pairs[:,:,-1].any(),"Bootstrap missing indicators")
    models = {arm:instantiate(seed,arm)[0] for arm in "ABC"}
    require(all(torch.equal(v,models["C"].state_dict()[k]) for k,v in models["B"].state_dict().items()),
            "B/C shared initialization")
    c = models["C"]
    perm = torch.randperm(32,generator=torch.Generator().manual_seed(seed))
    relabeled = replace(obs,nodes=obs.nodes[perm],pairs=obs.pairs[:,perm],
                        edge_index=torch.argsort(perm)[obs.edge_index])
    with torch.no_grad():
        baseline = c(obs)
        after_permutation = c(relabeled)
        inv = torch.argsort(perm)
        require(torch.allclose(baseline[:148],after_permutation[:148],atol=2e-6) and
                torch.allclose(baseline[148:].reshape(32,2),after_permutation[148:].reshape(32,2)[inv],atol=2e-6),
                "Actor is not node permutation equivariant")
        connectivity = replace(obs,edge_index=torch.argsort(perm)[obs.edge_index])
        require(float((c(connectivity)-baseline).abs().max())>1e-5,"Topology change invisible")
        message = obs.chain_edge.clone()
        message[0] += .7
        require(float((c(replace(obs,chain_edge=message))-baseline).abs().max())>1e-5,"Service data volume invisible")
    rng = np.random.default_rng(seed_for(seed,"zero-gs"))
    latent = baseline.numpy()
    reference = at.decode_placement(cfg,env,latent[:92],seed).matrix
    disabled = decode(cfg,env,"C",latent,seed,enable_residual=False).matrix
    zeroed = decode(cfg,env,"C",np.r_[latent[:92],np.zeros(120)],seed).matrix
    require(np.array_equal(reference,disabled) and np.array_equal(reference,zeroed),"Original decoder bitwise regression")
    displacement = []
    for _ in range(3):
        z = np.r_[latent[:92],latent[92:]+cfg.sigma*rng.normal(size=120)]
        placement = decode(cfg,env,"C",z,seed).matrix
        displacement.append(int(np.count_nonzero(placement!=reference)))
        require(np.linalg.matrix_rank(preference(z))<=2,"Residual rank")
    require(max(displacement)>0,"Low rank action does not affect the layout")
    mu=c(obs)
    z,lp=draw(mu,rng.normal(size=212),cfg.sigma)
    manual=(-.5*((z-mu)/cfg.sigma).square()-.5*np.log(2*np.pi)-np.log(cfg.sigma)).sum()
    require(torch.allclose(lp,manual,atol=5e-5),"Joint latent density")
    (-.7*lp).backward()
    group_grad = {k:float(torch.cat([p.grad.flatten() for p in getattr(c,k).parameters()]).norm())
                  for k in ("factor_a","factor_b","physical","service","interaction")}
    require(all(x>0 and np.isfinite(x) for x in group_grad.values()),"Missing graph or factor score gradient")
    output={}
    for arm,d in models.items():
        inference,solver,replicas=[],[],[]
        for i in range(4):
            start=perf_counter()
            with torch.no_grad():
                m=d(env) if arm=="A" else d(observe(env,None,None))
            inference.append(perf_counter()-start)
            require(len(m)==(212 if arm=="C" else 92),"Actor action dimension")
            start=perf_counter()
            layout=decode(cfg,env,arm,m.numpy(),seed+i).matrix
            solver.append(perf_counter()-start)
            replicas.append(int(layout.sum()))
        output[arm]=dict(parameters=sum(p.numel() for p in d.parameters()),inference=inference,decode=solver,replicas=replicas)
        actor, gate = instantiate(seed,arm)
        mu = actor(env) if arm=="A" else actor(obs)
        opt = torch.optim.Adam(actor.parameters(),lr=cfg.d_lr)
        gopt = torch.optim.Adam(gate.value.parameters(),lr=.001)
        credit = [(None,draw(mu,rng.normal(size=len(mu)),cfg.sigma)[1],gate(torch.zeros(12))[1]) for _ in range(8)]
        snapshot = mature.digest(scheduler.state_dict())
        rows = [{"gs":i,"action":"BOOTSTRAP" if i==1 else "REDEPLOY"} for i in range(1,9)]
        audit = at.update(cfg,actor,scheduler,opt,replay,gate,gopt,rows,credit,[],1,0,
            period_updates=SimpleNamespace(online_start=at.parameters(scheduler.online),
                target_start=at.parameters(scheduler.target),cursor=0,metrics=[],budget=0),
            d_credit_offset=torch.zeros(8),return_targets=-torch.arange(1.,9.))
        require(audit["d_samples"]==8 and audit["d_updates"]==1 and audit["d_change"]>0
                and audit["replay_size"]==len(replay) and mature.digest(scheduler.state_dict())==snapshot,
                "Full fixed-S update interface")
        output[arm]["synthetic_update_returned"]=True
    return dict(arms=output,residual_hamming=displacement,score_gradient=group_grad,
        permutation=True,topology=True,chain_data=True,original_decoder_bitwise=True)
