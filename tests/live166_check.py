"""Frozen interface checks using the actual continuous-time engine."""
from dataclasses import asdict
import hashlib
import json
import time

import numpy as np

from training.environment import Environment, load_library, read_catalog, read_routes
from training.live166 import attach, snapshot, feedback, require, same, match, GS


def save(folder,row):
    raw = json.dumps(row,allow_nan=False)
    with (folder/"steps.jsonl").open("a",encoding="utf-8") as fp:
        fp.write(raw+"\n")
    print("LIVE",raw,flush=True)


def hotspot(env,cat):
    # Independent failure fixture. Never substitutes for a sampled matrix.
    frame = env.resources()
    ram,ssd = frame[32:64],frame[64:96]
    layout = np.zeros((22,32),dtype=np.uint8)
    used = set()
    for service in (1,2,3,4,5,6,0,7):
        group = cat.stages[:,0]==service
        r,d = cat.stages[group,6:].sum(axis=0)
        choices = [j for j in range(32) if j not in used and ram[j]>=r and ssd[j]>=d]
        j = min(choices,key=lambda host:frame[host])
        used.add(j)
        layout[group,j] = 1
    return layout


def check_input(pol,h,obs,n,b,prior,cat,periods):
    import torch
    net = pol.actor
    actual = []
    hook = net.encode.register_forward_pre_hook(lambda _,args:actual.append(args[0].detach().numpy().copy()))
    entered = []
    first = net.layers[0].register_forward_pre_hook(lambda _,args:entered.append(args[0].detach()))
    try:
        sc = net(h)
    finally:
        hook.remove()
        first.remove()
    u, = actual
    require(u.shape==(22,32,31),"encoder dimensions")
    # Reconstruct every channel from independent public counters and catalog.
    z = np.empty_like(u)
    for i,(service,k,size,work,inp,out,ram,ssd) in enumerate(cat.stages):
        downstream = b.frame[135+i] if k+1<size else out
        z[i,:,:8] = np.eye(8)[int(service)]
        z[i,:,8:10] = [k/3,size/3]
        z[i,:,10:13] = np.log1p([b.frame[112+i],b.frame[134+i],downstream])/4
        z[i,:,13:15] = [ram/24,ssd/330]
        z[i,:,20:27] = 0
        if n:
            z[i,:,20] = b.values["bins"][0,:,int(service)]/900
            z[i,:,21] = b.values["bins"][1:n,:,int(service)].sum(0)/(900*(n-1))
            z[i,:,22] = 1
            z[i,:,25] = b.values["installed"][i]
            z[i,:,26] = 1
        z[i,:,23] = np.log1p(b.values["live"][i])
        z[i,:,24] = np.log1p(b.values["age"][i])
        z[i,:,30] = (b.frame[32:64]>=ram)&(b.frame[64:96]>=ssd)
    z[:,:,15:18] = b.frame[:96].reshape(3,32).T/[32,40,640]
    z[:,:,18] = np.log1p(obs[6848:6880]+obs[6880:6912])
    pressure = np.zeros(136) if n==0 else (b.values["shared"]-prior.values["shared"])/GS
    z[:,:,19] = pressure[:32]
    z[:,:,27:30] = [b.report.area/4436208000.,b.meta["high"]/3600,1-b.report.time/(GS*periods)]
    match(u,z,"network input channels",1e-10,1e-10)
    match(h.links.numpy(),np.column_stack((np.log1p(obs[6912:7016]),pressure[32:])),"links")
    if net.time_map is not None:
        # Independent physical oracle using the queue ledger, not the network's input helper.
        same(h.valid.numpy(),np.broadcast_to(np.arange(24)[:,None,None]<n,(24,32,8)),"valid")
        match(900*h.rates.numpy(),b.values["bins"],"ordered real arrivals",0,1e-9)
        raw = np.concatenate((b.values["bins"]/900,h.valid.numpy()/np.sqrt(24.)),0).transpose(2,1,0)
        expected = net.encode(torch.tensor(z)) + torch.tensor(raw[cat.stages[:,0].astype(int)]) @ net.time_map.weight.T
        if getattr(net,"physical168",None) is not None:
            extra = np.column_stack((np.log1p(obs[6848:6912].reshape(2,32).T),
                                     np.broadcast_to(h.risk_bins.numpy(),(32,8))))
            expected = expected + torch.tensor(extra) @ net.physical168.weight.T
        match(entered[0].numpy(),expected.numpy(),"ordered stage/AP mapping",1e-10,1e-10)
    return sc,float(np.max(np.abs(u-z)))


def controls_equal(a,b):
    # The second DLL has the same compile flags with no queue event observer.
    ra,rb = a.report(),b.report()
    same(list(asdict(ra).values()),list(asdict(rb).values()),"control report")
    same(list(a.risk().values()),list(b.risk().values()),"control risk")
    same(a.resources(),b.resources(),"control frame")
    same(a.resource_times(),b.resource_times(),"control shared clocks")
    require(a.audit()==b.audit(),"control traffic")
    for first,second in zip(a.traffic_totals(),b.traffic_totals()):
        same(first,second,"control dispatch and edge entries")
    if not ra.done and not a.risk()["reason"]:
        za,na = a.observe()
        zb,nb = b.observe()
        same(za,zb,"control raw observations")
        require(na==nb,"control history length")


def actor_setup(lib,env,cat,first,paths,ordered=False):
    import torch
    from agents.deployment.policy165 import Policy
    policy = Policy(lib.Kernel(first.frame.tolist()),ordered=ordered).eval()
    spec = policy.kernel.catalog()
    same(np.array(spec["caps"]),first.frame[32:96].reshape(2,32).T,"exact capacity binding")
    same(np.array(spec["nodes"]).ravel(),first.frame[:32],"initial CPU")
    same(spec["need"],cat.stages[:,6:],"stage costs")
    same(spec["stages"],np.column_stack((cat.stages[:,:3],first.frame[112:134],
                                         first.frame[134:156],cat.stages[:,5])),"initial stage catalog")
    same(spec["routes"],paths,"actual directed paths")
    same(spec["bandwidth"],cat.links[:,2],"actual rates")
    same(paths.sum(-1)==0,np.eye(32,dtype=bool),"local routes")
    require(paths.sum()==3488,"directed hop count")
    return policy


def check_targets(r,prior,b,x,dt,targets_y,mask,d):
    # Directly rederive targets independently of the prediction tensor.
    same(mask.sum(2)[:,:,[0,1,3]],np.ones((22,32,3),dtype=int),"observed channels")
    same(mask.sum(2)[:,:,2],d["wire"]>0,"wire missingness")
    same(mask[:,:,1,0],x,"action-conditioned supervision")
    match(targets_y[:,:,0]*dt,d["finish"]+d["live"]-d["radio"],"rate and conservation",1e-10,1e-9)
    match(targets_y[:,:,1]*dt,np.broadcast_to(d["shared"][:32],(22,32)),"cpu target")
    match(targets_y[:,:,2]*d["wire"],d["shared_wire"],"path target",1e-8,1e-6)
    match(targets_y[:,:,3]*dt,d["live"],"pending change")
    require(not ((mask[:,:,0]&mask[:,:,1]).any()),"counterfactual label")
    # Full, partially observed and terminal records keep raw numerators.
    return dict(label_entries=int(mask.sum()),wire_cells=int(mask[:,:,1,2].sum()+mask[:,:,0,2].sum()),
                old_completions_on_off=int(d["finish"][x==0].sum()),
                dispatched=int(d["flow"].sum()),hop_entries=int(d["entered"].sum()),
                new_on_off=int(d["flow"][x==0].sum()),
                wire_seconds=float(d["wire"].sum()),wire_shared_seconds=float(d["shared_wire"].sum()),
                peak_CPU_shared=float(targets_y[:,:,1].max()),pending_delta=int(d["live"].sum()))


def tag(policy):
    h = hashlib.sha256()
    for p in policy.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def run(case,seed,dll,control,lib,folder,*,ordered=False):
    from contextlib import ExitStack
    from training.live166 import check_frame, boundary_observation, state, targets, measured_loss
    if ordered:
        from agents.deployment.temporal167 import state
    from training.deployment_feedback import outcome
    periods = 4 if case in ("settlement","fulltail","early_light") else 168
    # Explicit second physical workload, provided by the existing diagnostic
    # engine, for a short completed episode. The main Actor case is unthinned.
    arm = 2 if case in ("settlement","early_light") else 0
    limit = 4
    # Control replays the same matrix under the original 168-period build.
    require(bool(control)==(case in ("actor","early_full")),"missing control replay")
    d = load_library(dll)
    cat,paths = read_catalog(d),read_routes(d)
    with ExitStack() as stack:
        env = stack.enter_context(Environment(d,seed,periods,occupancy=True))
        attach(env,arm)
        ref = stack.enter_context(Environment(load_library(control),seed,periods,occupancy=True)) if control else None
        if ref:
            controls_equal(env,ref)
        b = snapshot(env)
        initial = b.frame.copy()
        check_frame(cat,b.frame)
        raw_invalid = np.zeros((22,32),np.uint8)
        try:
            env.validate_layout(raw_invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError("uncovered action accepted")
        require(env.report()==b.report,"validation mutated environment")
        policy = None
        if case=="stress":
            x = hotspot(env,cat)
        else:
            import torch
            policy = actor_setup(lib,env,cat,b,paths,ordered)
            stack.enter_context(torch.no_grad())
            initial_hash = tag(policy)
        before = None
        steps = []
        calls = tail_calls = cpu_changes = work_changes = input_changes = 0
        save(folder,dict(test=case,seed=seed,arm=arm,horizon=periods,limit=limit,
             actor=None if policy is None else initial_hash,reference=bool(ref),
             route_sha256=hashlib.sha256(np.asarray(paths,dtype=np.uint8).tobytes()).hexdigest()))
        while not b.stop:
            tail = b.report.time>=periods*GS
            if not tail and len(steps)>=limit:
                break
            record = dict(index=len(steps),tail=tail,start=b.report.time)
            bundle = dict(frame_before=b.frame)
            if not tail:
                obs,n = boundary_observation(env,b,before)
                bundle["observation"] = obs
                record["valid_bins"] = n
                if policy is not None:
                    h = state(cat,obs,n,b,before,periods,policy.actor.stage.dtype)
                    sc,input_error = check_input(policy,h,obs,n,b,before,cat,periods)
                    draw = seed*1000+len(steps)
                    rec = policy.score(sc,seed=draw)
                    calls += 1
                    x = rec.x.numpy().copy()
                    bundle.update({k:v.numpy() for k,v in vars(h).items()})
                    bundle["forecast"] = sc.forecast.numpy()
                    record.update(draw=draw,logpi=rec.logs[0].item(),input_error=input_error)
                    if before is not None:
                        same(obs[6144:6848].astype(np.uint8),previous_x.ravel(),"prior action")
                        record["changed_bits"] = int(np.count_nonzero(x!=previous_x))
                    previous_x = x.copy()
            else:
                require(len(steps)>=periods and tail_calls<6,"unresolved tail, no terminal label")
                tail_calls += 1
                same(x,b.values["installed"],"tail must keep X")
            env.validate_layout(x)
            require(x.shape==(22,32) and x.dtype==np.uint8 and x.flags.c_contiguous,"invalid action ABI")
            require((x<=1).all() and (x.sum(1)>0).all(),"coverage")
            require((x.T@cat.stages[:,6:]<=b.frame[32:96].reshape(2,32).T).all(),"physical capacity")
            raw = x.tobytes()
            start = time.monotonic()
            done = env.step(x)
            end = snapshot(env)
            record["elapsed_s"] = round(time.monotonic()-start,4)
            require(x.tobytes()==raw and done==end.report.done,"execution mismatch")
            require(end.report.time>b.report.time,"no elapsed exposure")
            if not end.stop:
                same(end.report.time-b.report.time,GS,"full nonterminal GS")
            if ref:
                ref.step(x)
                controls_equal(env,ref)
                record["control_equal"] = True
            dt = end.report.time-b.report.time
            same(end.frame[32:96],initial[32:96],"capacity permutation changed")
            if end.risk["reason"] and dt<GS:
                match(dt,end.risk["time"]-b.report.time,"cutoff exposure",0,0)
            check_frame(cat,end.frame)
            switch = not tail and not end.risk["reason"] and end.report.time<GS*periods
            same(end.meta["frames"],b.meta["frames"]+int(switch),"frame index")
            if not switch:
                same(end.frame,b.frame,"unexpected frame advance")
            if tail:
                same(end.report.arrived,b.report.arrived,"tail counted background")
            c,w,i = (int(np.count_nonzero(end.frame[q]!=b.frame[q])) for q in
                     (slice(0,32),slice(112,134),slice(134,156)))
            cpu_changes+=c;work_changes+=w;input_changes+=i
            y,mask,delta = targets(b,end,x)
            label_info = check_targets(record,b,end,x,dt,y,mask,delta)
            # Settlement has a separate physical record, never a new Actor target.
            if not tail and policy is not None:
                installed = torch.tensor(end.values["installed"],dtype=torch.uint8)
                replay = policy(h,action=installed)
                require(torch.equal(rec.x,installed) and rec.y==replay.y,"kernel action differs")
                match(rec.logs.numpy(),replay.logs.numpy(),"replay under the original state",0,1e-11)
                losses = measured_loss(sc.forecast,y,mask)
                per_channel = []
                forecast = sc.forecast.numpy()[:,:,:8].reshape(22,32,2,4)
                # Independent gather by actual action instead of masking both heads.
                actual = forecast[np.arange(22)[:,None],np.arange(32)[None,:],x]
                for channel,loss in enumerate(losses):
                    valid = delta["wire"]>0 if channel==2 else np.ones_like(x,dtype=bool)
                    if not valid.any():
                        require(loss is None,"missing exposure counted")
                        per_channel.append(None)
                    else:
                        measured = np.mean((actual[:,:,channel][valid]-y[:,:,channel][valid])**2)
                        match(measured,loss.item(),"conditional targets",1e-11,1e-11)
                        per_channel.append(loss.item())
                record.update(replay_error=float((rec.logs-replay.logs).abs().max()),
                              mse=per_channel,supervised=int(mask.sum()))
                bundle.update(target=y,observed=mask)
            else:
                record.update(supervised=0)
            # Keep fingerprints of exogenous inputs separate from the chosen action.
            origin = env.audit()
            record.update(frame_sha256=hashlib.sha256(b.frame.tobytes()).hexdigest(),
                          arrival_fingerprint=origin["fingerprint"],service_counts=origin["counts"])
            record.update(duration=dt,action_sha256=hashlib.sha256(raw).hexdigest(),K=int(x.sum()),
                          report=asdict(end.report),risk=end.risk,meta=end.meta,labels=label_info,
                          changes=[c,w,i],area_error=abs(end.report.area-end.risk["area"]),
                          frame_error=end.values["resource_error"].tolist())
            bundle.update(x=x,frame_after=end.frame,**delta)
            for key in ("live","radio","age","installed","suffix","shared","flow"):
                bundle[key+"_before"]=b.values[key]
                bundle[key+"_after"]=end.values[key]
            np.savez_compressed(folder/("step-%03d.npz"%len(steps)),**bundle)
            save(folder,record)
            before,b = b,end
            steps.append(end)
        result = feedback(steps,periods)
        if periods==168:
            validated = outcome([dict(report=asdict(t.report),risk=t.risk) for t in steps],limit)
            require(result["status"]==validated.status,"legacy status mismatch")
        if policy is not None:
            require(initial_hash==tag(policy) and all(p.grad is None for p in policy.parameters()),"Actor changed")
            require(calls==len(steps)-tail_calls,"policy calls or tail resampling")
        if case=="stress":
            require(result["status"]=="risk" and result["failure"]==1,"expected native protection")
        if case=="settlement":
            require(result["status"]=="settled" and tail_calls>0,"missing natural settlement")
            require(b.meta["background"]>0 and b.meta["tail_checks"]>0,"no real tail background")
        if case=="fulltail":
            require(result["status"] in ("settled","risk"),"test horizon did not terminate")
            # Early protection is a real terminal event. Coverage is checked
            # separately across both prespecified transition fixtures.
        if b.stop:
            try:
                env.step(x)
            except RuntimeError:
                pass
            else:
                raise AssertionError("step accepted after stop")
            require(env.report()==b.report,"attempt changed terminal state")
        save(folder,dict(**result,policy_calls=calls,tail_calls=tail_calls,changes=[cpu_changes,work_changes,input_changes],
                         action_periods=len(steps)-tail_calls))
        # Count only changes seen at subsequent decisions, not a final frame
        # that has been exposed but has not yet been used by the Actor.
        applied = [t.frame for t in steps[:max(0,calls-1)]]
        series = np.stack([initial,*applied])
        changed = np.count_nonzero(np.diff(series,axis=0),axis=0)
        return np.array([changed[:32].sum(),changed[112:134].sum(),
                         changed[134:156].sum(),b.meta["old_changed"]])
