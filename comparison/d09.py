"""D09. Historical DirectMatrix block training with fixed physical scheduling."""
from hashlib import sha256
import json
import subprocess
import time

import numpy as np
import torch

from agents.deployment.policy import decode_scores_original
from comparison.d06_physical import State, connect
from comparison.env_acceptance import arrivals, write
from comparison.legacy_dst import (ARCHIVE, BLOCK, SEED, SOURCE, Learners, key,
                                   macro_input, weights)
from comparison.physical import H, PROJECT, build
from simulation.demand_mix import MixDemand
from simulation.reward import holding_cost, switch_cost, system_reward
from simulation.topology import placement_features


SEEDS = range(SEED, SEED+5)
EVAL = range(126901, 126905)
BLOCKS = 4


class Physical(State):
    """Expose the two read-only Runner observations used by the old baseline."""
    def active(self):
        return int(self.stat()[0][1])

    def physical_snapshot(self):
        cpu, flight, links = np.empty((28,32)), np.empty((28,32)), np.empty(104)
        if self.lib.fast_snapshot_state(self.engine, cpu.ctypes.data, flight.ctypes.data,
                                        links.ctypes.data):
            raise ArithmeticError('snapshot')
        return cpu, flight, links


def episode(lib, out, learner, traffic, block=None):
    train = block is not None
    horizon = BLOCK if train else 4
    seed = learner.seed
    epoch = learner.counts['D']
    tag = f'{seed}-' + (f'train-{block}' if train else f'eval-{epoch}-{traffic}')
    source = MixDemand(traffic)
    sim = Physical(lib, lib.review_create(0, horizon))
    layouts, credits, steps = [], [], []
    previous = None
    old = np.zeros((28,32), dtype=bool)
    offset = 0
    # learn_block uses last completion ONLY through last > i*H. First boundary
    # with zero pending produces exactly this mask, including delayed cohorts.
    settled_by = np.full(horizon, (horizon+1)*H)
    try:
        for p in range(horizon):
            start = p*H
            if sim.now != start or len(source.history) != p:
                raise ArithmeticError('history/clock')
            features = placement_features(old, source)
            if train:
                node = source.node_demand(start, start+H)
                value = learner.baseline(macro_input(sim, old, node, previous, p))
                previous = node
                x, logp, draw, mean = learner.proposal(
                    features, p, key(seed,'DS',block,'population'), key(seed,'DS',block,'scene'))
                credits.append((logp,value))
            else:
                with torch.no_grad():
                    mean = learner.d(features).numpy()
                draw = mean
                x = decode_scores_original(mean)
            np.savez_compressed(out/f'{tag}-{p}.npz', layout=x, mean=mean, draw=draw,
                                features=features.numpy())
            layouts.append(x)
            sim.deploy(x.astype(np.uint8))
            raw = source.read(start, start+H)
            sim.step(arrivals(raw,offset), start+H)
            offset += len(raw)
            age = sim.ages(p+1)
            steps.append(dict(period=p+1, copies=int(x.sum()), by_stage=x.sum(1).tolist(),
                              matrix=sha256(x.tobytes()).hexdigest(), time_s=sim.now,
                              source_full_period_sha=sha256(raw.tobytes()).hexdigest(),
                              admitted=int(age[:,0].sum()), pending=int(age[:,1].sum())))
            if sim.stopped:
                break
            if age[:,0].sum()!=offset:
                raise ArithmeticError('arrival ledger')
            done = np.flatnonzero(age[:,1]==0)
            settled_by[done] = np.minimum(settled_by[done], start+H)
            old = x
            source.advance()

        while not sim.stopped and sim.ages(horizon)[:,1].any():
            end = source.clock+1
            raw = source.read(source.clock,end)
            sim.step(arrivals(raw,offset),end)
            offset += len(raw)
            if end == source.period*H:
                source.advance()

        stats = sim.stat()[0]
        age = sim.ages(len(steps))
        result = dict(tag=tag, seed=seed, training=train, traffic=traffic,
                      before=epoch, steps=steps, severe=sim.stopped, seconds=sim.now,
                      admitted=int(age[:,0].sum()), pending=int(age[:,1].sum()),
                      live=int(stats[1]), peak=int(stats[2]), sustained_s=float(stats[3]),
                      original_return=None, mean_ms=None, before_hash=weights(learner.d))
        if sim.stopped:
            if stats[1]<=2500 or abs(stats[3]-30)>1e-6:
                raise ArithmeticError('severe guard')
            result['snapshot_sha'] = sim.save(out/f'{tag}.chk')
        else:
            if age[:,1].any() or (age[:,0]<=0).any() or len(steps)!=horizon:
                raise ArithmeticError('unsettled')
            rewards = []
            for p, x in enumerate(layouts):
                n, done, delay = sim.cohort(p)
                if n!=done or n!=age[p,0] or not np.isclose(delay,age[p,2]):
                    raise ArithmeticError('cohort accounting')
                fee = switch_cost(layouts[p-1],x) if p else 0.
                rewards.append(float(system_reward(delay/n, holding_cost(x), fee)))
            result.update(original_return=sum(rewards), rewards=rewards,
                          mean_ms=float(1000*age[:,2].sum()/age[:,0].sum()))
            if train:
                learner.learn_block(credits,rewards,settled_by)
                torch.save(dict(d=learner.d.state_dict(), baseline=learner.baseline.state_dict(),
                                dopt=learner.dopt.state_dict(), gopt=learner.gopt.state_dict(),
                                offset=learner.offset), out/f'{tag}.pt')
            else:
                check = sim.overall(layouts)
                if not (np.isclose(check['original_return'],sum(rewards))
                        and np.isclose(check['mean_ms'],result['mean_ms'])):
                    raise ArithmeticError('evaluation mismatch')
        result.update(after=learner.counts['D'], after_hash=weights(learner.d))
        changed = train and not sim.stopped
        if result['after']!=epoch+int(changed) or (result['before_hash']!=result['after_hash'])!=changed:
            raise ArithmeticError('update mismatch')
        print(tag, len(steps), round(sim.now,2), result['pending'], result['after'],
              result['original_return'], result['mean_ms'], flush=True)
        return result
    finally:
        sim.close()



def run(out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    expected = json.loads((PROJECT/'research/D09/initial.json').read_bytes())
    models = {s:Learners(s) for s in SEEDS}
    for s, learner in models.items():
        if {k:learner.hashes()[k] for k in ('D','baseline')} != expected[str(s)]:
            raise RuntimeError('historical initialization')
    lib, meta = build(out,acceptance=True)
    connect(lib)
    files = ['comparison/d09.py','comparison/legacy_dst.py','comparison/physical.py',
             'comparison/d06_physical.py','comparison/env_acceptance.py',
             'comparison/env_acceptance.cpp','comparison/physical.cpp','agents/deployment/policy.py',
             'simulation/demand_mix.py','simulation/reward.py','simulation/topology.py',
             'configs/environment.yaml','configs/services.yaml','configs/training.yaml']
    write(out/'manifest.json',dict(sha=sha, historical=SOURCE, archive=ARCHIVE, initial=expected,
          train={s:[key(s,'DS',b,'traffic') for b in range(BLOCKS)] for s in SEEDS},
          evaluation=list(EVAL), block=BLOCK, blocks=BLOCKS, gs_seconds=H,
          scheduler='review_create(0)', torch=str(torch.__version__), numpy=np.__version__,
          code={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in files}, **meta))
    rows = []
    def record(result):
        rows.append(result)
        write(out/'summary.json',dict(sha=sha,complete=False,results=rows))

    for seed, model in models.items():
        for b in range(BLOCKS):
            result = episode(lib,out,model,key(seed,'DS',b,'traffic'),b)
            record(result)
            if result['severe']:
                break
    for seed, final in models.items():
        versions = [Learners(seed),final] if final.counts['D'] else [final]
        for item in versions:
            for traffic in EVAL:
                record(episode(lib,out,item,traffic))
        if final.counts['S'] or final.counts['T'] or final.counts['D']!=final.counts['baseline']:
            raise ArithmeticError('unexpected updates')
    write(out/'summary.json',dict(sha=sha,complete=True,results=rows,
          updates={s:m.counts for s,m in models.items()},wall_seconds=time.perf_counter()-start))


# D12 is an opt-in replacement experiment in the established source checkout.
# The historical D09 entry above remains reproducible.
def connect_continuous(lib):
    import ctypes as C
    connect(lib)
    v,i,d=C.c_void_p,C.c_int,C.c_double
    for name,ret,args in [('review_continuous',None,[v]),('review_state',i,[v,v,v,v]),
            ('review_save_training',i,[v,C.c_char_p]),('review_restore_training',v,[C.c_char_p])]:
        fn=getattr(lib,name);fn.restype,fn.argtypes=ret,args
    return lib


def verify_global_value(out,library,data_path=None,traffic=(127701,127702,127703),global_layouts=2,collect_only=False,selected_actions=None):
    """D17: complete counterfactual returns, held-out value and global actions."""
    import ctypes as C
    import os
    import pickle
    from copy import deepcopy
    from agents.deployment.policy import GlobalPlacementPolicy,DeploymentValue
    from training.deployment import CohortCredit
    torch.set_num_threads(1)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    started=time.monotonic()
    if data_path:
        data=torch.load(data_path,weights_only=False)
        rows=data['rows'];features=data['features'];actions=data['actions']
    else:
        lib=connect_continuous(C.CDLL(str(library.resolve())))
        layouts=np.load(PROJECT/'runs/results/D15/validation01/layouts.npz')
        staged=layouts['staged'].astype(bool);whole=layouts['whole'].astype(bool)
        from simulation.topology import CPU
        thin=staged.copy();eligible=np.flatnonzero(thin[27]);chosen=eligible[np.argmin(CPU[eligible])]
        thin[27]=False;thin[27,chosen]=True
        init=Physical(lib,lib.review_create(0,3));lib.review_continuous(init.handle)
        try:
            obs=full_state(init,MixDemand(127701),CohortCredit(3),np.zeros((28,32),bool),0,3,relations=True)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20261241);model=GlobalPlacementPolicy()
            generator=torch.Generator().manual_seed(20261368)
            actions={};certificates=[]
            for i in range(global_layouts):
                tick=time.monotonic()
                with torch.no_grad():a=model.action(obs,generator)
                with torch.no_grad():b=model.action(obs,latent=a['latent'])
                np.testing.assert_array_equal(a['matrix'],b['matrix'])
                torch.testing.assert_close(a['logp'],b['logp'],rtol=0,atol=0)
                actions['global'+str(i)]=a['matrix']
                np.savez_compressed(out/f'global{i}.npz',matrix=a['matrix'],latent=a['latent'].numpy())
                certificates.append(dict(name='global'+str(i),copies=int(a['matrix'].sum()),
                    counts=a['matrix'].sum(1).tolist(),seconds_including_replay=time.monotonic()-tick,
                    latent_log_density=float(a['logp']),**a['certificate']))
            write(out/'allocation.json',dict(sha=sha,actions=certificates))
        finally:init.close()
        actions=dict(staged=staged,whole=whole,**actions)
        if selected_actions:actions={k:actions[k] for k in selected_actions}
        np.savez_compressed(out/'layouts.npz',**actions,bottleneck=thin)
        rows=[];features=[]

        def advance(sim,source,offset,end,digests=None):
            while source.clock<end:
                until=min(end,source.clock+300.)
                raw=source.read(source.clock,until)
                sim.step(arrivals(raw,offset),until);offset+=len(raw)
                if sim.stopped or sim.now!=until:raise RuntimeError('Continuous branch failed')
                if digests is not None:digests.update(raw.tobytes())
            return offset

        for seed in traffic:
            for history,prefix in (('healthy',staged),('backlog',thin)):
                sim=Physical(lib,lib.review_create(0,3));lib.review_continuous(sim.handle)
                source=MixDemand(seed);ledger=CohortCredit(3)
                try:
                    sim.deploy(prefix.astype('uint8'));offset=advance(sim,source,0,H)
                    ledger.record(0,sim.ages(1),holding_cost(prefix));source.advance()
                    before=pickle.dumps(source)
                    obs=full_state(sim,source,ledger,prefix,1,3,relations=True)
                    assert pickle.dumps(source)==before
                    checkpoint=out/f'prefix-{seed}-{history}.chk'
                    if lib.review_save_training(sim.handle,os.fsencode(checkpoint)):raise OSError('State checkpoint')
                    torch.save(dict(obs=obs,source=source,ledger=ledger,offset=offset,old=prefix),checkpoint.with_suffix('.pt'))
                    initial_age=sim.ages(1).copy();initial_pending=sim.active()
                finally:sim.close()
                for name,x in actions.items():
                    tick=time.monotonic();handle=lib.review_restore_training(os.fsencode(checkpoint))
                    if not handle:raise OSError('Restore branch')
                    branch=Physical(lib,handle);flow=deepcopy(source);credit=deepcopy(ledger);count=offset
                    stream=sha256();credits=[];costs=[];previous=prefix
                    try:
                        for period,layout in ((1,x),(2,staged)):
                            fee=float(holding_cost(layout)+switch_cost(previous,layout))
                            branch.deploy(layout.astype('uint8'))
                            count=advance(branch,flow,count,(period+1)*H,stream)
                            r=credit.record(period,branch.ages(period+1),fee)
                            credits.append(r);costs.append(fee);flow.advance();previous=layout
                        future_hash=stream.hexdigest();tail_period=3
                        while branch.ages(3)[:,1].any():
                            # Actual background traffic continues; no pending guard or dropped jobs.
                            until=min(flow.clock+1,flow.period*H)
                            count=advance(branch,flow,count,until)
                            if until==flow.period*H or not branch.ages(3)[:,1].any():
                                credits.append(credit.record(tail_period,branch.ages(3),0.))
                                tail_period+=1
                                if until==flow.period*H:flow.advance()
                        age=branch.ages(3)
                        assert not age[:,1].any()
                        target=sum(.99**i*r for i,r in enumerate(credits))
                        cost=sum(.99**i*c for i,c in enumerate(costs))
                        delay=10*sum(.99**(j-1)*(a[2]-(initial_age[0,2]+initial_age[0,3] if j==0 else 0.))/a[0]
                                     for j,a in enumerate(age) if a[0])
                        np.testing.assert_allclose(target,-delay-cost,rtol=1e-9,atol=1e-7)
                        features.append(DeploymentValue.features(obs,x))
                        rows.append(dict(seed=seed,history=history,action=name,initial_pending=initial_pending,
                            target=float(target),delay=float(delay),cost=float(cost),target_arrivals=int(age[:,0].sum()),
                            pending=0,settled_time=branch.now,credits=credits,costs=costs,
                            future_hash=future_hash,seconds=time.monotonic()-tick))
                        print('D17 branch',rows[-1],flush=True)
                        write(out/'branches.json',dict(sha=sha,complete=False,rows=rows))
                    finally:branch.close()
        for seed in traffic:
            hashes={r['future_hash'] for r in rows if r['seed']==seed}
            assert len(hashes)==1,'Counterfactual future streams differ'
        data=dict(sha=sha,rows=rows,features=np.array(features),actions=actions,
                  library_sha256=sha256(library.read_bytes()).hexdigest())
        torch.save(data,out/'dataset.pt');features=data['features']
        write(out/'branches.json',dict(sha=sha,complete=True,rows=rows))
    if collect_only:
        result=dict(sha=sha,physical_branches=len(rows),complete=True,actor_updates=0,wall_seconds=time.monotonic()-started)
        write(out/'results.json',result)
        return result
    train=np.array([r['seed']!=127703 and r['action']!='global1' for r in rows])
    f=torch.tensor(features,dtype=torch.float32)
    y=torch.tensor([np.log1p(r['delay']) for r in rows],dtype=torch.float32)
    targets=np.array([r['target'] for r in rows]);cost=torch.tensor([r['cost'] for r in rows])
    denom=max(1.,float(targets[train].std()))
    reports=[]
    for seed in (20261242,20261243,20261244):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);critic=DeploymentValue(f.shape[1])
        critic.calibrate_inputs(f[train]);optimizer=torch.optim.Adam(critic.parameters(),lr=.003)
        losses=[]
        for step in range(1000):
            prediction=critic(f[train]);loss=(prediction-y[train]).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(),10.,error_if_nonfinite=True);optimizer.step()
            if step in (0,99,499,999):losses.append(dict(step=step+1,log_delay_mse=float(loss.detach())))
        with torch.no_grad():pred=critic.value(f,cost).numpy()
        groups={}
        for label,mask in dict(train=train,new_demand=np.array([r['seed']==127703 and r['action']!='global1' for r in rows]),
            new_layout=np.array([r['seed']!=127703 and r['action']=='global1' for r in rows]),
            both_new=np.array([r['seed']==127703 and r['action']=='global1' for r in rows])).items():
            rmse=float(np.sqrt(np.mean((pred[mask]-targets[mask])**2)))
            groups[label]=dict(n=int(mask.sum()),rmse=rmse,nrmse=rmse/denom)
        contrasts=[]
        for i,a in enumerate(rows):
            for j,b in enumerate(rows[:i]):
                deployment=a['seed']==b['seed'] and a['history']==b['history'] and a['action']!=b['action']
                backlog=a['seed']==b['seed'] and a['action']==b['action'] and a['history']!=b['history']
                if (deployment or backlog) and not (train[i] and train[j]):
                    delta=targets[i]-targets[j];estimated=float(pred[i]-pred[j])
                    contrasts.append(dict(a=i,b=j,kind='deployment' if deployment else 'backlog',
                        actual=float(delta),predicted=estimated,correct=bool(delta*estimated>0)))
        accuracy=sum(c['correct'] for c in contrasts)/len(contrasts)
        reports.append(dict(seed=seed,history=losses,groups=groups,contrast_accuracy=accuracy,
                            predictions=pred.tolist(),contrasts=contrasts,
                            passed=all(g['nrmse']<=.1 for k,g in groups.items() if k!='train') and accuracy>=.9))
        torch.save(dict(critic=critic.state_dict(),seed=seed,train=train),out/f'critic-{seed}.pt')
        print('D17 value',seed,groups,'contrast',accuracy,flush=True)
    result=dict(sha=sha,data_sha=data['sha'],formal_actor_updates=0,
                physical_branches=len(rows),train_samples=int(train.sum()),heldout_samples=int((~train).sum()),
                training_return_std=denom,value_reports=reports,all_passed=all(r['passed'] for r in reports),
                wall_seconds=time.monotonic()-started,
                limitations=['Finite frozen continuation Q, not universal optimal value or trained policy performance.',
                    'One matched external realization per demand seed; no claim of exact expectation.',
                    'Global allocation symmetry does not prove learned encoder equivariance.'])
    write(out/'results.json',result)
    return result


def verify_real_return_gradient(out):
    """One discarded optimizer step; no deployment or formal actor training."""
    from training.deployment import GlobalScoreLearner
    torch.set_num_threads(1)
    root=PROJECT/'runs/results/D17/check01'
    obs=torch.load(root/'prefix-127702-healthy.pt',weights_only=False)['obs']
    data=torch.load(root/'dataset.pt',weights_only=False)
    learner=GlobalScoreLearner(20261241);samples=[learner.sample(obs),learner.sample(obs)]
    targets=[]
    for i,s in enumerate(samples):
        original=np.load(root/f'global{i}.npz')
        np.testing.assert_array_equal(s['latent'].numpy(),original['latent'])
        np.testing.assert_array_equal(s['matrix'],original['matrix'])
        row=next(r for r in data['rows'] if r['seed']==127702 and r['history']=='healthy' and r['action']==f'global{i}')
        assert row['pending']==0
        targets.append(row['target'])
    before=float(samples[0]['logp']-samples[1]['logp'])
    update=learner.update_pair(samples,targets)
    with torch.no_grad():
        d=learner.policy.distribution(obs)
        after=float(d.log_prob(samples[0]['latent']).sum()-d.log_prob(samples[1]['latent']).sum())
    assert targets[0]>targets[1] and after>before
    result=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        mode='One disposable real-return mechanism update, weights not deployed or retained.',
        dataset_sha256=sha256((root/'dataset.pt').read_bytes()).hexdigest(),targets=targets,
        conditional_policy_replay_exact=True,latent_log_density_difference_before=before,
        latent_log_density_difference_after=after,update=update,formal_actor_training=False,
        interpretation='Better observed latent gained relative density; no matrix probability or performance-improvement claim.')
    write(out/'results.json',result)
    return result


def fit_workload_value(out,data_path,extra_path=None,validation_path=None,frozen=None):
    """D17 final mechanism: hard current-work bound, separately trained effects."""
    from agents.deployment.policy import WorkloadValue
    torch.set_num_threads(1)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    def read(path):
        d=torch.load(path,weights_only=False);cache={};features=[]
        for row in d['rows']:
            key=(row['seed'],row['history'])
            if key not in cache:cache[key]=torch.load(path.parent/f'prefix-{key[0]}-{key[1]}.pt',weights_only=False)['obs']
            features.append(WorkloadValue.features(cache[key],d['actions'][row['action']]))
        f=torch.tensor(np.array(features),dtype=torch.float64)
        assert all(row['delay']+1e-6>=float(f[i,0]) for i,row in enumerate(d['rows']))
        return d['rows'],f
    rows,f=read(data_path)
    if extra_path:
        er,ef=read(extra_path);rows+=er;f=torch.cat((f,ef))
    y=torch.tensor([r['delay'] for r in rows],dtype=torch.float64)
    refs={(r['seed'],r['history']):i for i,r in enumerate(rows) if r['action']=='staged'}
    reference=torch.tensor([refs[(r['seed'],r['history'])] for r in rows])
    fingerprints=[sha256(p.read_bytes()).hexdigest() for p in (data_path,extra_path) if p]
    reports=[]
    for seed in (20261262,20261263,20261264):
        with torch.random.fork_rng(devices=[]):torch.manual_seed(seed);model=WorkloadValue().double()
        checkpoint=(frozen or out)/f'workload-{seed}.pt';history=[]
        if frozen:
            saved=torch.load(checkpoint,weights_only=False)
            assert saved['data_hashes']==fingerprints
            model.load_state_dict(saved['model'])
        else:
            optimizer=torch.optim.Adam(model.parameters(),lr=.01)
            for step in range(3000):
                p=model(f)
                loss=(torch.log1p(p)-torch.log1p(y)).square().mean()
                loss+=((torch.asinh((p-p[reference])/.1)-torch.asinh((y-y[reference])/.1))**2).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                if step in (0,999,2999):history.append(dict(step=step+1,loss=float(loss.detach())))
            torch.save(dict(sha=sha,model=model.state_dict(),data_hashes=fingerprints),checkpoint)
        sets=[('development',rows,f)]
        if validation_path:
            vr,vf=read(validation_path);sets.append(('fresh',vr,vf))
        evaluations={}
        for name,rs,ff in sets:
            truth=np.array([r['target'] for r in rs]);cost=np.array([r['cost'] for r in rs])
            with torch.no_grad():pred=-model(ff).numpy()-cost
            assert (pred<=-ff[:,0].numpy()-cost+1e-7).all()
            pairs=[]
            for i,a in enumerate(rs):
                for j,b in enumerate(rs[:i]):
                    kind=('deployment' if a['seed']==b['seed'] and a['history']==b['history'] and a['action']!=b['action'] else
                          'history' if a['seed']==b['seed'] and a['action']==b['action'] and a['history']!=b['history'] else None)
                    if kind:
                        delta=truth[i]-truth[j];estimate=pred[i]-pred[j]
                        pairs.append(dict(a=i,b=j,kind=kind,actual=float(delta),predicted=float(estimate),correct=bool(delta*estimate>0)))
            meaningful=[p for p in pairs if abs(p['actual'])>=.05]
            relative=np.abs(pred-truth)/np.maximum(1.,np.abs(truth))
            evaluations[name]=dict(predictions=pred.tolist(),truth=truth.tolist(),bounds=ff[:,0].tolist(),
                rmse=float(np.sqrt(np.mean((pred-truth)**2))),max_relative_error=float(relative.max()),
                mean_relative_error=float(relative.mean()),contrasts=pairs,
                all_direction_accuracy=sum(p['correct'] for p in pairs)/len(pairs),
                meaningful_direction_accuracy=sum(p['correct'] for p in meaningful)/len(meaningful),
                passed=bool(relative.max()<=.1 and sum(p['correct'] for p in meaningful)/len(meaningful)>=.9))
        reports.append(dict(seed=seed,history=history,coefficients=(torch.nn.functional.softplus(model.coefficients)+torch.tensor([1.,0.])).detach().tolist(),
            evaluations=evaluations,checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()))
        print('D17 workload',seed,{k:{x:v[x] for x in ('rmse','max_relative_error','meaningful_direction_accuracy','passed')} for k,v in evaluations.items()},flush=True)
    result=dict(sha=sha,development_files=[str(p) for p in (data_path,extra_path) if p],data_hashes=fingerprints,
        validation_path=str(validation_path) if validation_path else None,
        validation_sha256=sha256(validation_path.read_bytes()).hexdigest() if validation_path else None,
        actor_updates=0,value_optimizer_steps=0 if frozen else 9000,training_samples=len(rows),reports=reports)
    write(out/'results.json',result)
    return result


def fit_contrast_value(out,data_path,validation_path=None,frozen=None):
    """D17 paired-scale revision. Validation data never enter fitting/scaling."""
    from agents.deployment.policy import ContrastValue
    torch.set_num_threads(1)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    def read(path):
        d=torch.load(path,weights_only=False);rows=d['rows'];candidate=[];reference=[];refdelay=[];cache={}
        lookup={(r['seed'],r['history']):r['delay'] for r in rows if r['action']=='staged'}
        for r in rows:
            key=(r['seed'],r['history'])
            if key not in cache:
                saved=torch.load(path.parent/f'prefix-{key[0]}-{key[1]}.pt',weights_only=False)
                cache[key]=saved['obs']
            obs=cache[key]
            candidate.append(ContrastValue.features(obs,d['actions'][r['action']]))
            reference.append(ContrastValue.features(obs,d['actions']['staged']))
            refdelay.append(lookup[key])
        return rows,torch.tensor(np.array(candidate),dtype=torch.float32),torch.tensor(np.array(reference),dtype=torch.float32),np.array(refdelay)
    rows,f,ref,refdelay=read(data_path)
    target=np.array([r['delay'] for r in rows]);cost=torch.tensor([r['cost'] for r in rows])
    base_target=torch.tensor(np.log1p(refdelay),dtype=torch.float32)
    effect_target=torch.tensor(target-refdelay,dtype=torch.float32)
    anchor=np.array([r['action']=='staged' for r in rows]);reports=[]
    for seed in (20261252,20261253,20261254):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);model=ContrastValue(f.shape[1])
        history=[]
        checkpoint=(frozen or out)/f'contrast-{seed}.pt'
        if frozen:
            saved=torch.load(checkpoint,weights_only=False)
            assert saved['train_data_sha256']==sha256(data_path.read_bytes()).hexdigest()
            assert saved['features']==f.shape[1]
            model.load_state_dict(saved['model'])
        else:
            model.base.calibrate_inputs(ref[anchor]);model.effect.calibrate_inputs(torch.cat((f,ref)))
            model.effect_scale.fill_(max(.01,float(effect_target.std(unbiased=False))))
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            for step in range(1500):
                b,a=model(f,ref)
                loss=(b[anchor]-base_target[anchor]).square().mean()+((a-effect_target)/model.effect_scale).square().mean()
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True);optimizer.step()
                if step in (0,99,499,1499):history.append(dict(step=step+1,loss=float(loss.detach())))
            torch.save(dict(sha=sha,model=model.state_dict(),features=f.shape[1],train_data_sha256=sha256(data_path.read_bytes()).hexdigest()),checkpoint)
        sets=[('development',rows,f,ref)]
        if validation_path:
            vr,vf,vref,_=read(validation_path);sets.append(('fresh',vr,vf,vref))
        evaluations={}
        for name,rs,cf,rf in sets:
            costs=torch.tensor([r['cost'] for r in rs]);truth=np.array([r['target'] for r in rs])
            with torch.no_grad():pred=model.value(cf,rf,costs).numpy()
            contrasts=[]
            for i,a in enumerate(rs):
                for j,b in enumerate(rs[:i]):
                    kind=('deployment' if a['seed']==b['seed'] and a['history']==b['history'] and a['action']!=b['action'] else
                          'backlog' if a['seed']==b['seed'] and a['action']==b['action'] and a['history']!=b['history'] else None)
                    if kind:
                        delta=truth[i]-truth[j];estimate=float(pred[i]-pred[j])
                        contrasts.append(dict(a=i,b=j,kind=kind,actual=float(delta),predicted=estimate,correct=bool(delta*estimate>0)))
            groups={}
            for h in ('healthy','backlog'):
                select=np.array([r['history']==h for r in rs]);error=pred[select]-truth[select]
                groups[h]=dict(n=int(select.sum()),rmse=float(np.sqrt(np.mean(error**2))),
                    relative_rmse=float(np.sqrt(np.mean(error**2))/max(1.,np.abs(truth[select]).mean())))
            for kind in ('deployment','backlog'):
                pairs=[r for r in contrasts if r['kind']==kind]
                groups[kind+'_contrast']=dict(n=len(pairs),accuracy=sum(r['correct'] for r in pairs)/len(pairs),
                    rmse=float(np.sqrt(np.mean([(r['predicted']-r['actual'])**2 for r in pairs]))))
            evaluations[name]=dict(groups=groups,predictions=pred.tolist(),contrasts=contrasts)
        reports.append(dict(seed=seed,history=history,effect_scale=float(model.effect_scale),evaluations=evaluations,
                            checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()))
        print('D17 paired',seed,{k:v['groups'] for k,v in evaluations.items()},flush=True)
    result=dict(sha=sha,train_data=str(data_path),train_data_sha256=sha256(data_path.read_bytes()).hexdigest(),
        validation_data=str(validation_path) if validation_path else None,
        validation_data_sha256=sha256(validation_path.read_bytes()).hexdigest() if validation_path else None,
        actor_updates=0,value_optimizer_steps=0 if frozen else 3*1500,training_samples=len(rows),reports=reports)
    write(out/'results.json',result)
    return result


def verify_canonical_prototype(out,library):
    """D16 mechanism experiment; reference-state collection, no learned rollout."""
    import ctypes as C
    import os
    import pickle
    from copy import deepcopy
    from pathlib import Path
    from training.deployment import CanonicalActorCritic,CohortCredit
    from agents.deployment.policy import PrefixValue
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(library.resolve())))
    sim=Physical(lib,lib.review_create(0,4));lib.review_continuous(sim.handle)
    source=MixDemand(127601);ledger=CohortCredit(4)
    reference_file=Path('runs/results/D15/validation01/layouts.npz')
    reference=np.load(reference_file)['staged'].astype(bool)
    old=np.zeros((28,32),bool);observations=[];source_checks=[];offset=0
    try:
        before=pickle.dumps(source)
        observations.append(full_state(sim,source,ledger,old,0,4,relations=True))
        source_checks.append(pickle.dumps(source)==before)
        sim.deploy(reference.astype('uint8'))
        while source.clock<H:
            end=min(H,source.clock+300);raw=source.read(source.clock,end)
            sim.step(arrivals(raw,offset),end);offset+=len(raw)
            if sim.stopped:raise RuntimeError('Reference-state collection stopped')
        ledger.record(0,sim.ages(1),holding_cost(reference));source.advance()
        before=pickle.dumps(source)
        observations.append(full_state(sim,source,ledger,reference,1,4,relations=True))
        source_checks.append(pickle.dumps(source)==before)
        assert all(source_checks)
        native=out/'reference-boundary.chk'
        if lib.review_save_training(sim.handle,os.fsencode(native)):raise OSError('Reference checkpoint')
        torch.save(dict(observations=observations,source=source,ledger=ledger,reference=reference,offset=offset),out/'observations.pt')
        records=[]
        for seed in (20261219,20261220,20261221):
            model=CanonicalActorCritic(seed)
            for period,obs in enumerate(observations):
                started=time.monotonic();sample=model.sample(obs);elapsed=time.monotonic()-started
                with torch.no_grad():replay=model.policy.action(obs,trace=sample['trace'])
                np.testing.assert_array_equal(replay['matrix'],sample['matrix'])
                torch.testing.assert_close(replay['logps'],sample['logps'],rtol=0,atol=0)
                path=out/f'action-{seed}-{period}.npz'
                np.savez_compressed(path,matrix=sample['matrix'],trace=np.array(sample['trace']),
                                    logps=sample['logps'].numpy(),baselines=sample['baselines'].numpy())
                oracle=model.policy.oracle
                records.append(dict(seed=seed,period=period,copies=int(sample['matrix'].sum()),
                    count_by_stage=sample['matrix'].sum(1).tolist(),tokens=len(sample['trace']),
                    joint_logp=float(sample['logps'].sum()),sample_seconds=elapsed,
                    oracle_calls=oracle.calls,oracle_cache_hits=oracle.hits,milp_calls=oracle.milps,
                    artifact_sha256=sha256(path.read_bytes()).hexdigest()))
                print('D16 action',records[-1],flush=True)
            # Full checkpoint replay includes independent optimizers, scale and RNG.
            saved=deepcopy(model.state_dict());clone=CanonicalActorCritic(seed+1);clone.load_state_dict(saved)
            a=model.sample(observations[1]);b=clone.sample(observations[1])
            assert a['trace']==b['trace']
            torch.testing.assert_close(a['logps'],b['logps'],rtol=0,atol=0)
            torch.testing.assert_close(a['baselines'],b['baselines'],rtol=0,atol=0)
        # Fixed historical critic-target fitting is a separate disposable model.
        historical=Path('runs/results/D14/recovery01/baseline/paused.pt')
        saved=torch.load(historical,weights_only=False)
        obs_history=[saved['rollout'][0]['obs'],saved['current']['obs']]
        original=json.loads(Path('runs/results/D14/resume-baseline/summary.json').read_bytes())
        targets=torch.tensor(original['rows'][1]['update']['targets'],dtype=torch.float64)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261230);critic=PrefixValue()
        initial_prefix=[(np.zeros((28,32),bool),0,0,0,-1,0)]
        with torch.no_grad():
            states=[critic.state_features(o).detach() for o in obs_history]
            before=torch.cat([critic.output(critic.features(s,initial_prefix)) for s in states])
        critic.output.rescale(targets)
        with torch.no_grad():preserved=torch.cat([critic.output(critic.features(s,initial_prefix)) for s in states])
        torch.testing.assert_close(before,preserved,rtol=0,atol=.002)
        parameters=[*critic.prefix.parameters(),*critic.hidden.parameters(),*critic.output.parameters()]
        optimizer=torch.optim.Adam(parameters,lr=.01)
        history=[]
        for iteration in range(256):
            values=torch.cat([critic.output(critic.features(s,initial_prefix)) for s in states])
            loss=((values-targets)/critic.output.sigma).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if iteration in (0,15,63,127,255):history.append(dict(step=iteration+1,normalized_mse=float(loss.detach())))
        with torch.no_grad():after=torch.cat([critic.output(critic.features(s,initial_prefix)) for s in states])
        fitting=dict(target_kind='Historical D14 two-step TD/GAE targets; not new-policy value ground truth.',
            checkpoint_sha256=sha256(historical.read_bytes()).hexdigest(),targets=targets.tolist(),
            predictions_before=before.tolist(),predictions_after=after.tolist(),history=history,
            raw_rmse_before=float((before-targets).square().mean().sqrt()),
            raw_rmse_after=float((after-targets).square().mean().sqrt()),
            rescaling_max_error=float((before-preserved).abs().max()),
            mechanism_fit_steps=256,encoder_frozen_for_this_fit=True,
            interpretation='Two-point representability check only, no heldout/generalization claim; disposable fitted weights.')
        # Verify actual value paths on a real current-environment boundary state.
        value=critic(observations[1],initial_prefix).sum()
        parameters=[(n,p) for n,p in critic.named_parameters()]
        gradients=torch.autograd.grad(value,[p for _,p in parameters],allow_unused=True)
        paths={group:sum(float(g.abs().sum()) for (n,_),g in zip(parameters,gradients)
                        if n.startswith('encoder.'+group+'.') and g is not None)
               for group in ('stage','node','joint','relation')}
        assert all(v>0 for v in paths.values())
        assert sim.now==H
        result=dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            mode='Mechanism validation only; zero learned-policy physical transitions.',
            physical_reference_seconds=H,reference_arrivals=offset,reference_pending=sim.active(),
            source_read_is_pure=source_checks,library_sha256=sha256(library.read_bytes()).hexdigest(),
            actions=records,checkpoint_next_action_reproduced=True,critic_fit=fitting,value_path_gradient_l1=paths,
            observations_sha256=sha256((out/'observations.pt').read_bytes()).hexdigest(),
            reference_layout_sha256=sha256(reference_file.read_bytes()).hexdigest(),
            reference_native_sha256=sha256(native.read_bytes()).hexdigest(),
            limitations=['No policy training performance or convergence claim.',
                        'Canonical initial distribution differs from D14.',
                        'Neural encodings approximate full Markov inputs; no sufficient-latent claim.'])
        write(out/'results.json',result)
        return result
    finally:sim.close()


def audit_learning_design(out):
    """D15: historical tensor diagnostics only, no simulator or optimizer step."""
    import math
    from pathlib import Path
    from agents.deployment.policy import JointPlacementPPO,RelationalPlacementPPO
    root=Path('runs/results/D14')
    audit=json.loads((root/'audit-training/audit.json').read_bytes())
    recorded={str(Path(k).resolve()):v['sha256'] for r in audit['results'] for k,v in r['artifacts'].items()}
    result={}
    torch.set_num_threads(1)
    for arm,cls in [('baseline',JointPlacementPPO),('relational',RelationalPlacementPPO)]:
        path=root/f'resume-{arm}'/'paused.pt';actual=sha256(path.read_bytes()).hexdigest()
        if actual!=recorded[str(path.resolve())]:raise ValueError('Historical checkpoint hash changed')
        saved=torch.load(path,weights_only=False);actor=cls();actor.load_state_dict(saved['actor'])
        obs=saved['current']['obs']
        _,_,value=actor.encode(obs)
        selected=[(n,p) for n,p in actor.named_parameters() if n.startswith(('stage.','node.','joint.','relation.','relation_cell.','relation_stop.'))]
        grads=torch.autograd.grad(value,[p for _,p in selected],allow_unused=True)
        unused={group:all(g is None for (n,_),g in zip(selected,grads) if n.startswith(group+'.'))
                for group in ('stage','node','joint')}
        if arm=='relational':
            unused.update({group:all(g is None for (n,_),g in zip(selected,grads) if n.startswith(group+'.'))
                for group in ('relation','relation_cell','relation_stop')})
        assert all(unused.values())
        # Final tanh hidden units lie in [-1,1], for every possible input.
        bound=float(actor.value[-1].weight.detach().abs().sum()+actor.value[-1].bias.detach().abs().sum())
        rows=json.loads((root/f'resume-{arm}'/'summary.json').read_bytes())['rows']
        targets=[v for r in rows if r['update'] for v in r['update']['targets']]
        advantages=[v for r in rows if r['update'] for v in r['update']['advantages']]
        aliases=[]
        for period,matrix in enumerate(saved['layouts']):
            count=np.asarray(matrix).sum(1)
            aliases.append(dict(period=period,copies=int(count.sum()),
                log10_sequences_same_matrix=float(sum(math.lgamma(int(n)+1) for n in count)/math.log(10))))
        result[arm]=dict(checkpoint_sha256=actual,execution_sha=saved['sha'],updates=saved['updates'],
            current_period=saved['current']['period'],value_on_recorded_state=float(value.detach()),
            absolute_value_head_upper_bound=bound,targets=targets,advantages=advantages,
            value_has_no_parameter_path_through=unused,matrix_alias_counts=aliases)
    report=dict(analysis_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        mode='Historical D14 arrays; no physical replay under D15 resources, no gradients applied.',
        results=result,stop_reference={str(m):4/(m+4) for m in (32,16,8)},
        stop_reference_note='Analytic zero-cell-logit reference with STOP bias log(4), not measured probabilities.',
        alias_note='Every ordering of copies within each stage gives the same legal matrix; count is product of factorials.',
        limitations=['No causal performance attribution from these structural diagnostics.',
                     'An arbitrary action-independent baseline does not bias complete Monte Carlo policy gradients; bootstrapped values need separate analysis.'])
    write(out/'diagnosis.json',report)
    print(json.dumps(report),flush=True)
    return report


def full_state(sim,source,ledger,old,period,horizon,relations=False):
    """Full current arrays are the observation; no queue truncation/top-k."""
    from simulation.topology import CPU,WORK,INPUT,OUT,RAMSSD_STAGE,RAMSSD_NODE,STAGE_SERVICE,PATHS
    jobs_n=sim.lib.review_state(sim.handle,None,None,None)
    if jobs_n<0:raise ArithmeticError('Not a consumed arrival boundary')
    jobs=np.empty((jobs_n,16));resources=np.empty((168,6));meta=np.empty(4)
    if sim.lib.review_state(sim.handle,jobs.ctypes.data,resources.ctypes.data,meta.ctypes.data)!=jobs_n:
        raise ArithmeticError('State observation changed')
    users,demand=source.decision_state()
    # Old layout and fixed graph/service identities remain explicit inputs.
    stage=np.column_stack((WORK,INPUT,OUT,RAMSSD_STAGE,old))
    node=np.column_stack((CPU,RAMSSD_NODE,np.arange(32)//8,old.T,PATHS))
    ages=sim.ages(min(period,horizon))
    observation=dict(jobs=jobs,resources=resources,users=users,demand=demand,meta=meta,
        ledger=np.column_stack((np.arange(len(ages)),ages)),stage=stage,node=node,
        clock=np.array([period,horizon,float(period>=horizon),ledger.gamma]))
    if relations:
        from simulation.topology import SERVICES
        queue=np.zeros((28,2));node_queue=np.zeros((32,2))
        if len(jobs):
            lookup=np.full((10,3),-1,int)
            for service,chain in enumerate(SERVICES):lookup[service,:len(chain)]=chain
            ids=lookup[jobs[:,4].astype(int),jobs[:,5].astype(int)]
            np.add.at(queue[:,0],ids,1.)
            np.add.at(queue[:,1],ids,np.maximum(0,meta[0]-jobs[:,2]))
            cpu=jobs[:,8]<32;nodes=jobs[cpu,8].astype(int)
            remaining=np.maximum(0,jobs[cpu,13]-jobs[cpu,14]*(meta[0]-resources[nodes,2]))
            np.add.at(node_queue[:,0],nodes,remaining)
            np.add.at(node_queue[:,1],nodes,1.)
        observation.update(placement_rates=source.current_node_rates().T[STAGE_SERVICE],
                           placement_queues=queue,placement_node_queues=node_queue)
    return observation


def run_continuous(out,args):
    """One preregistered attempt; pause on wall budget, never on backlog."""
    import ctypes as C
    import os
    from training.deployment import PlacementPPO,CohortCredit
    torch.set_num_threads(1)
    started=time.monotonic()
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if args.d12_library:
        library=args.d12_library.resolve();lib=C.CDLL(str(library))
        meta=dict(dll_sha256=sha256(library.read_bytes()).hexdigest())
    else:
        lib,meta=build(out,acceptance=True)
        library=(out/('physical.dll' if os.name=='nt' else 'physical.so')).resolve()
    connect_continuous(lib)
    loaded=(torch.load(args.d12_resume or args.d12_checkpoint,weights_only=False)
            if args.d12_resume or args.d12_checkpoint else None)
    variant=loaded.get('variant','baseline') if loaded else (getattr(args,'d14',None) or 'baseline')
    if getattr(args,'d14',None) and args.d14!=variant:raise ValueError('Checkpoint policy variant mismatch')
    relational_state=bool(getattr(args,'d14',None)) or (loaded is not None and loaded.get('experiment')=='D14')
    learner=PlacementPPO(args.d12_seed,variant=variant)
    source=MixDemand(args.d12_traffic)
    horizon=args.d12_periods
    if args.d12_resume:
        state=loaded
        args.d12_seed=state['model_seed']
        if state['library_sha']!=meta['dll_sha256']:
            # Explicit compatibility proof for the D12 reader-bound correction.
            # No event, reward, scheduling or file-format change is permitted.
            native_files=('simulation/native/native_exact.cpp','simulation/native/native_api.cpp',
                'simulation/native/scenario.hpp','comparison/env_acceptance.cpp','comparison/physical.cpp')
            for name in native_files:
                previous=subprocess.check_output(['git','show',state['sha']+':'+name])
                if name.endswith('native_exact.cpp'):
                    previous=previous.replace(b'read_vector(f,r.jobs,100000);',
                        b'read_vector(f,r.jobs,compact_requests ? ring_requests.size() : requests.size());')
                if name=='comparison/env_acceptance.cpp':
                    previous=previous.replace(b'\r\n',b'\n').replace(
                        b'        double rest=0.;\n'
                        b'        for(const auto&j:r.jobs)rest+=max(0.,j.remaining-(e.now-r.last)*j.rate);\n'
                        b'        summary[8]=max(summary[8],abs(r.submitted-load[i]*r.cap-rest));',
                        b'        // D14: check one resource-ledger timestamp without two large rounded\n'
                        b'        // current-time sums. This is read-only; event/scheduler math is unchanged.\n'
                        b'        long double rest=0.;\n'
                        b'        for(const auto&j:r.jobs)rest+=static_cast<long double>(j.remaining);\n'
                        b'        const long double error=static_cast<long double>(r.submitted)-r.served-r.discarded-rest;\n'
                        b'        summary[8]=max(summary[8],static_cast<double>(std::abs(error)));')
                if previous.replace(b'\r\n',b'\n')!=(PROJECT/name).read_bytes().replace(b'\r\n',b'\n'):
                    raise ValueError('Incompatible native resume source: '+name)
            receipt=json.loads((library.parent/'manifest.json').read_bytes())
            if receipt['dll_sha256']!=meta['dll_sha256']:raise ValueError('Unregistered reader upgrade')
            for name in native_files[:3]:
                if receipt['sources'][name]!=sha256((PROJECT/name).read_bytes()).hexdigest():
                    raise ValueError('Reader upgrade build/source mismatch')
            meta['resume_previous_library_sha256']=state['library_sha']
        horizon=state['horizon'];source=state['source'];ledger=state['ledger']
        learner.actor.load_state_dict(state['actor']);learner.optimizer.load_state_dict(state['optimizer'])
        learner.generator.set_state(state['generator']);learner.updates=state['updates']
        handle=lib.review_restore_training(os.fsencode(args.d12_resume.with_suffix('.chk')))
        if not handle:raise RuntimeError('Cannot restore continuous state')
        sim=Physical(lib,handle)
        old,period,offset=state['old'],state['period'],state['offset']
        layouts,costs,rollout,rows,current=tuple(state[k] for k in ('layouts','costs','rollout','rows','current'))
        initial_hash=state['initial_hash']
    else:
        if args.d12_checkpoint:
            state=loaded
            learner.actor.load_state_dict(state['actor'])
        sim=Physical(lib,lib.review_create(0,horizon));lib.review_continuous(sim.handle)
        ledger=CohortCredit(horizon);old=np.zeros((28,32),bool)
        period=offset=0;layouts=[];costs=[];rollout=[];rows=[];current=None
        initial_hash=weights(learner.actor)
    manifest=dict(experiment='D14' if relational_state else 'D12',variant=variant,sha=sha,library=str(library),**meta,
        seed=args.d12_seed,traffic=source.seed,horizon=horizon,train=not args.d12_eval,
        wall_budget=args.d12_seconds,initial_hash=initial_hash,resume=str(args.d12_resume),
        configuration={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in
                      ('configs/environment.yaml','configs/services.yaml','configs/training.yaml')})
    from simulation.environment import NATIVE_LIBRARY_PATH
    manifest['base_library']=dict(path=str(NATIVE_LIBRARY_PATH),sha256=sha256(NATIVE_LIBRARY_PATH.read_bytes()).hexdigest())
    manifest['code']={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in
        ('agents/deployment/policy.py','training/deployment.py','comparison/d09.py',
         'comparison/physical.py','comparison/physical.cpp','comparison/env_acceptance.cpp',
         'simulation/demand.py','simulation/demand_mix.py','simulation/native/native_exact.cpp',
         'simulation/native/native_api.cpp','simulation/native/scenario.hpp')}
    write(out/'manifest.json',manifest)
    def checkpoint(label):
        path=out/(label+'.pt');native=path.with_suffix('.chk')
        if lib.review_save_training(sim.handle,os.fsencode(native)):raise OSError('Continuous checkpoint')
        torch.save(dict(actor=learner.actor.state_dict(),optimizer=learner.optimizer.state_dict(),
            generator=learner.generator.get_state(),updates=learner.updates,source=source,ledger=ledger,
            horizon=horizon,old=old,period=period,offset=offset,layouts=layouts,costs=costs,
            rollout=rollout,rows=rows,current=current,initial_hash=initial_hash,
            library_sha=meta['dll_sha256'],model_seed=args.d12_seed,sha=sha,
            variant=variant,experiment=manifest['experiment']),path)
        return str(path.resolve())
    try:
        status='running';last_checkpoint=checkpoint('initial')
        while not ledger.settled:
            if current is None:
                obs=full_state(sim,source,ledger,old,period,horizon,relations=relational_state)
                with torch.no_grad():
                    if period<horizon:
                        x,trace,logp,entropy,value=learner.actor.action(obs,learner.generator)
                    else:
                        x=old;trace=None;logp=entropy=torch.tensor(0.);value=learner.actor.encode(obs)[2]
                if period<horizon:
                    fee=float(holding_cost(x)+(switch_cost(old,x) if period else 0.))
                    layouts.append(x.copy());costs.append(fee);sim.deploy(x.astype('uint8'));old=x
                else:fee=0.
                current=dict(obs=obs,trace=trace,logp=float(logp),value=float(value),period=period,cost=fee)
                np.savez_compressed(out/f'action-{period}.npz',matrix=old,trace=np.array(trace or [],int))
            boundary=(period+1)*H
            end=min(boundary,sim.now+30.)
            raw=source.read(source.clock,end)
            sim.step(arrivals(raw,offset),end);offset+=len(raw)
            if sim.stopped:raise RuntimeError('Continuous training unexpectedly stopped')
            if sim.now!=end:raise RuntimeError('Physical clock failed to advance')
            if end%300==0:
                stat=sim.stat()[0]
                write(out/'live.json',dict(time_s=sim.now,pending=int(stat[1]),peak=int(stat[2]),
                    overload_seconds=float(stat[3]),updates=learner.updates,
                    wall_seconds=time.monotonic()-started))
            if end==boundary:
                reward=ledger.record(period,sim.ages(min(period+1,horizon)),current['cost'])
                source.advance()
                nxt=full_state(sim,source,ledger,old,period+1,horizon,relations=relational_state)
                with torch.no_grad():bootstrap=0. if ledger.settled else float(learner.actor.encode(nxt)[2])
                update=None
                if not args.d12_eval:
                    if period<horizon:
                        rollout.append(dict(current,reward=reward))
                        if len(rollout)==2 or period+1==horizon:
                            update=learner.update(rollout,bootstrap);rollout=[]
                    else:update=learner.tail_update(current['obs'],reward,nxt,ledger.settled)
                stat=sim.stat()[0]
                row=dict(period=period,time_s=sim.now,reward_increment=reward,
                    pending=int(stat[1]),peak=int(stat[2]),overload_seconds=float(stat[3]),
                    copies=int(old.sum()),update=update,actor_sha=weights(learner.actor))
                rows.append(row);print(json.dumps(row),flush=True)
                period+=1;current=None
                last_checkpoint=checkpoint(f'boundary-{period}')
                write(out/'progress.json',dict(rows=rows,checkpoint=last_checkpoint))
            if time.monotonic()-started>=args.d12_seconds and not ledger.settled:
                status='paused_wall_budget';last_checkpoint=checkpoint('paused');break
        else:status='settled'
        age=sim.ages(min(period,horizon))
        original=mean=None
        if ledger.settled:
            rewards=[float(system_reward(a[2]/a[0] if a[0] else 0.,c)) for a,c in zip(age,costs)]
            original=sum(rewards);mean=float(1000*age[:,2].sum()/age[:,0].sum())
            redistributed=sum(.99**r['period']*r['reward_increment'] for r in rows)
            target=sum(.99**p*r for p,r in enumerate(rewards))
            if not np.isclose(redistributed,target,rtol=1e-9,atol=1e-8):raise ArithmeticError('Reward identity')
        result=dict(status=status,sha=sha,periods=period,time_s=sim.now,updates=learner.updates,
            original_return=original,mean_ms=mean,rows=rows,checkpoint=last_checkpoint,
            final_hash=weights(learner.actor),initial_hash=initial_hash,
            wall_seconds=time.monotonic()-started)
        write(out/'summary.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
        return result
    finally:sim.close()


def audit_deployment(out,folder,library):
    """D13: fixed-state, fixed-RNG policy diagnostics, without physical advance."""
    import ctypes as C
    import os
    from pathlib import Path
    from unittest.mock import patch
    from agents.deployment.policy import JointPlacementPPO
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(library.resolve())))
    original_categorical=torch.distributions.Categorical
    inputs={}
    def saved(path):
        inputs[str(path)]=sha256(path.read_bytes()).hexdigest()
        return torch.load(path,weights_only=False)
    def probe(actor,obs,generator=None,trace=None):
        probs=[]
        def categorical(*args,**kwargs):
            dist=original_categorical(*args,**kwargs)
            probs.append(dist.probs.detach().double().numpy())
            return dist
        with torch.no_grad(),patch('torch.distributions.Categorical',side_effect=categorical):
            x,tokens,logp,_,_=actor.action(obs,generator,trace=trace)
        return x,tokens,float(logp),probs
    def describe(probs,x):
        coverage=probs[:28]
        normalized=[]
        for p in coverage:
            p=p[p>0]
            if len(p)>1:normalized.append(float(-(p*np.log(p)).sum()/np.log(len(p))))
        return dict(copies=int(x.sum()),copies_by_stage=x.sum(1).tolist(),
            coverage_entropy_over_log_legal_mean=float(np.mean(normalized)),
            coverage_max_probability_mean=float(np.mean([p.max() for p in coverage])),
            first_extra_stop_probability=float(probs[28][-1]),tokens=len(probs))
    rows=[]
    for seed in (20261215,20261216):
        final_dir=folder/('resume02-seed20261215' if seed==20261215 else 'train-seed20261216')
        final_path=Path(json.loads((final_dir/'summary.json').read_bytes())['checkpoint'])
        final=saved(final_path)
        for traffic in (127211,127212):
            source_dir=folder/f'eval-before-{seed}-{traffic}'
            path=source_dir/'initial.pt';before=saved(path)
            h=lib.review_restore_training(os.fsencode(path.with_suffix('.chk')))
            if not h:raise RuntimeError('Cannot restore audit state')
            sim=Physical(lib,h)
            try:
                now=sim.now
                obs=full_state(sim,before['source'],before['ledger'],before['old'],0,before['horizon'])
                nets=[]
                for state in (before,final):
                    actor=JointPlacementPPO();actor.load_state_dict(state['actor']);nets.append(actor)
                gen=torch.Generator();gen.set_state(before['generator'])
                x0,t0,lp0,p0=probe(nets[0],obs,gen)
                gen.set_state(before['generator'])
                x1,t1,lp1,p1=probe(nets[1],obs,gen)
                replay,_,lp1_on_old,p1_old=probe(nets[1],obs,trace=t0)
                np.testing.assert_array_equal(replay,x0)
                for version,x in (('before',x0),('after',x1)):
                    expected=np.load(folder/f'eval-{version}-{seed}-{traffic}'/'action-0.npz')['matrix']
                    np.testing.assert_array_equal(x,expected)
                conditional=[]
                for p,q in zip(p0,p1_old):
                    support=p>0
                    assert np.array_equal(support,q>0)
                    conditional.append(float((p[support]*(np.log(p[support])-np.log(q[support]))).sum()))
                assert sim.now==now==0.
                divergence=next((i for i,(a,b) in enumerate(zip(t0,t1)) if a!=b),None)
                rows.append(dict(seed=seed,traffic=traffic,physical_advance_s=0,
                    before=describe(p0,x0),after=describe(p1,x1),
                    changed_cells=int(np.count_nonzero(x0!=x1)),
                    changed_stages=int(np.count_nonzero(np.any(x0!=x1,axis=1))),
                    coverage_trace_identical=t0[:28]==t1[:28],
                    first_divergence_zero_based=divergence,
                    first_divergent_choices=None if divergence is None else [t0[divergence],t1[divergence]],
                    logp_before_trace_before=lp0,logp_before_trace_after=lp1_on_old,
                    conditional_kl_sum_on_one_before_trace_not_full_policy_kl=sum(conditional),
                    first_decision_total_variation=float(.5*np.abs(p0[0]-p1[0]).sum()),
                    saved_first_actions_reproduced=True))
            finally:sim.close()
    report=dict(experiment='D13',kind='deployment_diagnosis_no_training',
        sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        library=str(library.resolve()),library_sha256=sha256(library.read_bytes()).hexdigest(),
        input_checkpoints=inputs,
        code={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in
              ('comparison/d09.py','comparison/physical.py','agents/deployment/policy.py')},
        limitations=['Four recorded initial states only; no latency or reward measurement.',
            'Conditional KL along one trace is not an exact whole-policy KL.',
            'Entropy and changed cells do not establish deployment quality.'],results=rows)
    write(out/'diagnosis.json',report)
    print(json.dumps(rows),flush=True)
    return report


def audit_continuous_runs(out,folders,library):
    """Read-only final-state accounting and saved-RNG replay for D12/D14."""
    import ctypes as C
    import os
    from pathlib import Path
    from training.deployment import PlacementPPO
    torch.set_num_threads(1)
    lib=connect_continuous(C.CDLL(str(library.resolve())))
    records=[]
    for folder in folders:
        manifest=json.loads((folder/'manifest.json').read_bytes())
        summary=json.loads((folder/'summary.json').read_bytes())
        actions=[];skipped=[]
        for path in sorted(folder.glob('action-*.npz'),key=lambda p:int(p.stem.split('-')[-1])):
            period=int(path.stem.split('-')[-1])
            before=folder/('initial.pt' if period==0 else f'boundary-{period}.pt')
            if not before.exists():
                skipped.append(dict(period=period,reason='Action held across resume; audited in parent work unit'))
                continue
            state=torch.load(before,weights_only=False)
            if period>=state['horizon']:continue
            assert state['period']==period and state['current'] is None
            model=PlacementPPO(state['model_seed'],variant=state.get('variant','baseline'))
            model.actor.load_state_dict(state['actor']);model.generator.set_state(state['generator'])
            handle=lib.review_restore_training(os.fsencode(before.with_suffix('.chk')))
            if not handle:raise RuntimeError('Audit restore failed')
            sim=Physical(lib,handle)
            try:
                obs=full_state(sim,state['source'],state['ledger'],state['old'],period,state['horizon'],
                               relations=state.get('experiment')=='D14')
                saved=np.load(path)
                with torch.no_grad():
                    x,trace,logp,_,value=model.actor.action(obs,model.generator)
                    y,_,replay,_,_=model.actor.action(obs,trace=saved['trace'])
                np.testing.assert_array_equal(x,saved['matrix']);np.testing.assert_array_equal(y,x)
                np.testing.assert_array_equal(trace,saved['trace'])
                torch.testing.assert_close(logp,replay,rtol=0,atol=0)
                actions.append(dict(period=period,copies=int(x.sum()),tokens=len(trace),logp=float(logp),
                    value=float(value),checkpoint_sha256=sha256(before.read_bytes()).hexdigest()))
            finally:sim.close()
        final=Path(summary['checkpoint']);state=torch.load(final,weights_only=False)
        handle=lib.review_restore_training(os.fsencode(final.with_suffix('.chk')))
        if not handle:raise RuntimeError('Final audit restore failed')
        sim=Physical(lib,handle)
        try:
            stat=sim.stat()[0];assert sim.now==summary['time_s']
            assert state['updates']==summary['updates']
            age=sim.ages(min(state['period']+int(state['current'] is not None),state['horizon']))
            accounting=dict(time_s=sim.now,pending=int(stat[1]),peak=int(stat[2]),
                capacity_error=float(stat[4]),time_error=float(stat[5]),work_error=float(stat[8]),
                target_cohorts=age.tolist())
            assert stat[4]<1e-8 and stat[5]<1e-7 and stat[8]<1e-6
            if summary['status']=='settled':
                assert not age[:,1].any()
                rewards=[float(system_reward(a[2]/a[0] if a[0] else 0,c)) for a,c in zip(age,state['costs'])]
                target=sum(.99**i*r for i,r in enumerate(rewards))
                incremental=sum(.99**r['period']*r['reward_increment'] for r in state['rows'])
                assert np.isclose(target,incremental,rtol=1e-9,atol=1e-8)
                assert np.isclose(sum(rewards),summary['original_return'])
                assert np.isclose(1000*age[:,2].sum()/age[:,0].sum(),summary['mean_ms'])
                accounting.update(original_rewards=rewards,redistribution_error=incremental-target)
            else:assert summary['original_return'] is None and summary['mean_ms'] is None
        finally:sim.close()
        artifacts={}
        for suffix in ('.pt','.chk','.chk.monitor'):
            path=final.with_suffix(suffix)
            with path.open('rb') as stream:
                from hashlib import file_digest
                artifacts[str(path)]=dict(bytes=path.stat().st_size,sha256=file_digest(stream,'sha256').hexdigest())
        records.append(dict(folder=str(folder),variant=manifest.get('variant','baseline'),
            execution_sha=manifest['sha'],status=summary['status'],updates=summary['updates'],
            actions=actions,skipped_actions=skipped,accounting=accounting,artifacts=artifacts,
            original_return=summary['original_return'],mean_ms=summary['mean_ms']))
    report=dict(analysis_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        reader=str(library.resolve()),reader_sha256=sha256(library.read_bytes()).hexdigest(),results=records)
    write(out/'audit.json',report)
    print(json.dumps([dict(folder=r['folder'],actions=len(r['actions']),status=r['status']) for r in records]),flush=True)
    return report


def recover_paired_work_check(out,folders,reader,until):
    """Reproduce one identical pre-update physical prefix; verify old/new reports."""
    import ctypes as C
    import os
    import pickle
    import shutil
    from pathlib import Path
    from training.deployment import PlacementPPO
    torch.set_num_threads(1)
    started=time.monotonic();states=[];observations=[];models=[];manifests=[]
    for folder in folders:
        manifests.append(json.loads((folder/'manifest.json').read_bytes()))
        checkpoint=Path(json.loads((folder/'progress.json').read_bytes())['checkpoint'])
        states.append(torch.load(checkpoint,weights_only=False))
    assert all(s['updates']==0 and s['current'] is None for s in states)
    assert states[0]['period']==states[1]['period'] and states[0]['offset']==states[1]['offset']
    assert states[0]['horizon']==states[1]['horizon']
    assert states[0]['period']*H<until<(states[0]['period']+1)*H
    old_path=Path(manifests[0]['library'])
    assert sha256(old_path.read_bytes()).hexdigest()==states[0]['library_sha']==states[1]['library_sha']
    old=connect_continuous(C.CDLL(str(old_path)))
    new=connect_continuous(C.CDLL(str(reader.resolve())))
    sims=[]
    try:
        for folder,state in zip(folders,states):
            checkpoint=Path(json.loads((folder/'progress.json').read_bytes())['checkpoint'])
            handle=old.review_restore_training(os.fsencode(checkpoint.with_suffix('.chk')));assert handle
            sim=Physical(old,handle);sims.append(sim)
            obs=full_state(sim,state['source'],state['ledger'],state['old'],state['period'],state['horizon'],relations=True)
            observations.append(obs)
            model=PlacementPPO(state['model_seed'],variant=state['variant']);model.actor.load_state_dict(state['actor'])
            model.generator.set_state(state['generator'])
            with torch.no_grad():x,trace,lp,_,v=model.actor.action(obs,model.generator)
            recorded=np.load(folder/f"action-{state['period']}.npz")
            np.testing.assert_array_equal(x,recorded['matrix']);np.testing.assert_array_equal(trace,recorded['trace'])
            cost=float(holding_cost(x)+switch_cost(state['old'],x))
            state['layouts'].append(x.copy());state['costs'].append(cost);state['old']=x
            state['current']=dict(obs=obs,trace=trace,logp=float(lp),value=float(v),period=state['period'],cost=cost)
            state['generator']=model.generator.get_state();sim.deploy(x.astype('uint8'))
            models.append(model)
        for key in observations[0]:np.testing.assert_array_equal(observations[0][key],observations[1][key])
        np.testing.assert_array_equal(states[0]['old'],states[1]['old'])
        source=states[0]['source'];offset=states[0]['offset'];sim=sims[0]
        previous_live=json.loads((folders[0]/'live.json').read_bytes());checked_live=False
        def raw_report(lib,handle):
            arrays=[np.empty(shape) for shape in (9,(10,7),(28,14),168)]
            lib.review_report(handle,*(a.ctypes.data for a in arrays));return arrays[0]
        while sim.now<until:
            end=min(until,sim.now+30);batch=source.read(source.clock,end)
            sim.step(arrivals(batch,offset),end);offset+=len(batch)
            if end==previous_live['time_s']:
                raw=raw_report(old,sim.handle)
                assert int(raw[1])==previous_live['pending'] and int(raw[2])==previous_live['peak']
                checked_live=True
        assert checked_live
        old_report=raw_report(old,sim.handle)
        assert old_report[8]>1e-6 and old_report[4]<1e-8 and old_report[5]<1e-7
        physical=out/'replayed.chk';assert not old.review_save_training(sim.handle,os.fsencode(physical))
        h=new.review_restore_training(os.fsencode(physical));assert h
        corrected=Physical(new,h)
        try:
            new_report=corrected.stat()[0]
            np.testing.assert_array_equal(old_report[:8],new_report[:8])
            old_obs=full_state(sim,source,states[0]['ledger'],states[0]['old'],states[0]['period'],states[0]['horizon'],relations=True)
            new_obs=full_state(corrected,source,states[0]['ledger'],states[0]['old'],states[0]['period'],states[0]['horizon'],relations=True)
            for key in old_obs:np.testing.assert_array_equal(old_obs[key],new_obs[key])
        finally:corrected.close()
        recovered=[]
        for state in states:
            folder=out/state['variant'];folder.mkdir()
            path=folder/'paused.pt'
            shutil.copyfile(physical,path.with_suffix('.chk'))
            shutil.copyfile(str(physical)+'.monitor',str(path.with_suffix('.chk'))+'.monitor')
            state['source']=pickle.loads(pickle.dumps(source));state['offset']=offset
            state['recovery_analysis_sha']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
            torch.save(state,path);recovered.append(str(path.resolve()))
        report=dict(status='PASS',old_report=old_report.tolist(),new_report=new_report.tolist(),
            recovered=recovered,physical_state_equal=True,old_library=str(old_path),reader=str(reader.resolve()),
            old_library_sha256=sha256(old_path.read_bytes()).hexdigest(),reader_sha256=sha256(reader.read_bytes()).hexdigest(),
            analysis_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            wall_seconds=time.monotonic()-started)
        write(out/'recovery.json',report);print(json.dumps(report),flush=True)
        return report
    finally:
        for sim in sims:sim.close()
