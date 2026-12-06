"""Read-only history reconstruction and audit for optional replica scoring."""
from copy import deepcopy
from dataclasses import replace
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tracemalloc
import types
from unittest.mock import patch

import numpy as np
import torch

from edge_d import placement
from edge_d.replica_marginal import estimate
from edge_joint import adaptive_training as training
from edge_joint import matched_service as matched
from edge_joint.lifecycle_learning import PlannedPlacementPolicy

BASE = '5697739c5af7073525ff86c43b3f67aab47f9b5a'
HISTORY = '4295cb816fa14b62cf8e069e44567c98393e86fe'
ROOT = Path('runs/results/EXP126')
EXP115 = Path('runs/results/EXP115')
SEEDS = (20261113, 20261117)
PERIODS = (1, 33, 113)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def historical(name):
    return json.loads(subprocess.check_output(['git','show',f'{HISTORY}:research/EXP122/evidence/{name}']))


def module_at(name, path):
    module = types.ModuleType(name)
    module.__package__ = name.rpartition('.')[0]
    sys.modules[name] = module
    exec(compile(subprocess.check_output(['git','show',f'{BASE}:{path}']),path,'exec'),module.__dict__)
    return module


def load_json(path):
    return json.loads(path.read_text('utf8'))


def matrix(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8)).reshape(28,32).astype(bool)


def protected_inputs(protocol):
    files = [Path('runs/results/EXP114/resource_tables.json'),EXP115/'protocol.json']
    # Include immutable comparison and frozen configuration files.
    files += [Path(p) for p in subprocess.check_output(
        ['git','ls-files','--','configs','comparison','runs/results/comparison_evaluation'],text=True).splitlines()]
    for seed in SEEDS:
        prefix = EXP115/'multi'/f'seed{seed}'
        files += [prefix/'models/last.pt',prefix/'episodes/test.0.last.json']
        case = next(x for x in protocol['cases'] if x['seed']==seed and x['part']=='test' and x['index']==0)
        name = f"{case['lifecycle']['plan_seed']}.json"
        files += [EXP115/'plans'/name,EXP115/'plan_identities'/name]
    return {p.as_posix():sha(p) for p in files}


def setup_world(case, protocol):
    matched.ROOT = ROOT/'readonly_world_reconstruction'
    plan = f"{case['lifecycle']['plan_seed']}.json"
    dest = matched.ROOT/'plans'/plan
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(EXP115/'plans'/plan,dest)
    return matched._world(case,protocol['candidate'])


def measured_decode(fn, *args, **kwargs):
    with patch.object(placement,'linprog',wraps=placement.linprog) as lp, \
            patch.object(placement,'milp',wraps=placement.milp) as mip:
        start, cpu = time.perf_counter(), time.process_time()
        result=fn(*args,**kwargs)
        return result, dict(seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                            original_LP=lp.call_count,original_MILP=mip.call_count)


def audit_actions(env, learner, old_placement, old_policy, stored):
    cfg=learner.cfg
    key=stored['decoder_key']
    old = old_policy.PlannedPlacementPolicy()
    old.load_state_dict(learner.d.state_dict())
    features=learner.d.features(env)
    weights=deepcopy(torch.random.get_rng_state())
    np_before=deepcopy(learner.drng.bit_generator.state)
    with torch.no_grad():
        ref=old.features(env)
        assert torch.equal(ref,features)
        mean=learner.d.mean_from_features(features)
        assert torch.equal(mean,old.mean_from_features(ref)) and mean.numel()==92
    new_rng=np.random.default_rng()
    new_rng.bit_generator.state=np_before
    draw=mean + cfg.sigma * torch.as_tensor(learner.drng.normal(size=(92,)),dtype=mean.dtype)
    reference_draw=mean + cfg.sigma * torch.as_tensor(new_rng.normal(size=(92,)),dtype=mean.dtype)
    assert torch.equal(draw,reference_draw) and learner.drng.bit_generator.state==new_rng.bit_generator.state
    control=draw.detach().numpy()
    old_kwargs=dict(stage_controls=control[8:].reshape(28,3),link_priced=True)
    reference=old_placement.decode(env,control[:8],key,True,**old_kwargs)
    base,t0=measured_decode(training.decode_placement,cfg,env,control,key)
    assert np.array_equal(base.matrix,reference.matrix)
    assert (base.coverage_fallback,base.inventory_reroutes,base.global_cpu_lb,base.transport_cpu_ceiling)==(
        reference.coverage_fallback,reference.inventory_reroutes,reference.global_cpu_lb,reference.transport_cpu_ceiling)
    assert torch.equal(weights,torch.random.get_rng_state())
    original_optional=placement.decode(env,control[:8],key,True,include_optional=False,**old_kwargs).matrix
    # Independent reconstruction of the original optional admission scores.
    rng=np.random.default_rng(key)
    rng.standard_normal((env.K,env.N))
    demand=env.w.node_demand()
    stage_demand=demand[:,env.w.stage_service].T
    local=placement._standardize(-(stage_demand@env.w.path_seconds_per_mbit) /
                                 np.maximum(stage_demand.sum(1,keepdims=True),1e-9))
    work=stage_demand.sum(1)*env.w.stages[:,0]
    optional=(-3.5+control[4]+(.35+control[5])*local+control[6]*placement._standardize(work)[:,None]
              +rng.logistic(size=original_optional.shape))
    locality,_,redundancy=np.tanh(old_kwargs['stage_controls']).T[:,:,None]
    optional+=locality*local+redundancy
    start,cpu=time.perf_counter(),time.process_time()
    prediction=estimate(env, original_optional, demand)
    forecast=dict(seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
    tracemalloc.start()
    estimate(env,original_optional,demand)
    forecast['python_traced_peak_bytes']=tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    mask=prediction.eligible
    # Frozen resource recipe has precisely 0.08*2/32=0.005.
    assert env.cost['holding_weight'] * env.cost['resource_normalizer'] / env.N == .005
    change=np.tanh(prediction.reward/.1)
    q=optional+change
    admitted_before=mask & (optional>0.)
    admitted_after=mask & (q>0.)
    shared=np.flatnonzero((admitted_before & admitted_after).ravel())
    order=lambda r:shared[np.argsort(-r.ravel()[shared],kind='stable')]
    orig_order=order(optional)
    mod_order=order(q)
    modified,t1=measured_decode(training.decode_placement,replace(cfg,d_decoder=training.MARGINAL_DECODER),
                                env,np.r_[control,0.],key)
    assert (base.inventory_reroutes,base.coverage_fallback)==(modified.inventory_reroutes,modified.coverage_fallback)
    assert (t0['original_LP'],t0['original_MILP'])==(t1['original_LP'],t1['original_MILP'])
    assert np.all(modified.matrix[original_optional]) and modified.matrix.shape==(28,32)
    assert modified.matrix.dtype==np.bool_ and modified.matrix.any(1).all()
    assert np.all(modified.matrix.T@env.spec<=env.capacity+1e-7)
    magnitudes={name:[float(values[mask].min()),float(values[mask].max())] for name,values in
                vars(prediction).items() if name!='eligible'}
    other,_=measured_decode(training.decode_placement,replace(cfg,d_decoder=training.MARGINAL_DECODER),
                            env,np.r_[control,-2.],key)
    return dict(legacy_strict_matrix_match=True,original_actor_latent=control.tolist(),
                old_decode=t0,new_decode=t1,marginal=forecast,component_ranges=magnitudes,
                eligible=int(mask.sum()),new_admissions=int((admitted_after & ~admitted_before).sum()),
                lost_admissions=int((admitted_before & ~admitted_after).sum()),
                shared_positions_reordered=int(np.count_nonzero(orig_order!=mod_order)),
                old_copies=int(base.matrix.sum()),new_copies=int(modified.matrix.sum()),
                matrix_hamming=int(np.count_nonzero(base.matrix!=modified.matrix)),
                control_sensitivity_hamming=int(np.count_nonzero(other.matrix!=modified.matrix)),
                base_matrix=training.matrix_hex(original_optional),old_matrix=training.matrix_hex(base.matrix),
                new_matrix=training.matrix_hex(modified.matrix))


def restore_zero_step(seed):
    source=matched.Learners(seed,arm='multi',replica_marginal=True)
    # Allocate legal Adam buffers manually to test nonempty optimizer state
    # without running an optimizer step or injecting data into a learning run.
    weight=source.d.strength.weight
    source.dopt.state[weight].update(step=torch.tensor(3.),exp_avg=torch.full_like(weight,.25),
                                    exp_avg_sq=torch.full_like(weight,.125))
    state=source.state()
    filename=ROOT/'model_roundtrip_fixture.pt'
    torch.save(state,filename)
    restored=matched.Learners(seed,arm='multi',replica_marginal=True)
    restored.restore(torch.load(filename,map_location='cpu',weights_only=False))
    assert restored.hashes()==state['hashes']
    recovered=restored.dopt.state[restored.d.strength.weight]
    assert all(torch.equal(recovered[k],v) for k,v in source.dopt.state[weight].items())
    np.testing.assert_array_equal(restored.drng.normal(size=93),source.drng.normal(size=93))
    with torch.no_grad():
        features=torch.ones(28,32,39)
        assert torch.equal(restored.d.mean_from_features(features),source.d.mean_from_features(features))
    z=source.d.mean_from_features(features)
    action=z.detach()+.25
    logp=torch.distributions.Normal(z,source.cfg.sigma).log_prob(action).sum()
    grads=torch.autograd.grad(-logp,tuple(source.d.strength.parameters()))
    return dict(checkpoint=filename.as_posix(),sha256=sha(filename),weights_rng_optimizer_equal=True,
                sampled_dimensions=len(z),test_strength_score_gradient_norm=float(torch.cat(
                    [p.flatten().detach() for p in grads]).norm()), optimizer_steps_executed=0)


def unchanged_reward_and_update():
    names=('credit_targets','update')
    path='edge_joint/adaptive_training.py'
    before=ast.parse(subprocess.check_output(['git','show',f'{BASE}:{path}']))
    after=ast.parse(Path(path).read_text('utf8'))
    for n in names:
        target=lambda tree: next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==n)
        assert ast.dump(target(before))==ast.dump(target(after))
    return list(names)


def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--label',default='audit')
    args=parser.parse_args()
    if not args.label.isalnum():
        raise ValueError('Audit label must be alphanumeric')
    ROOT=ROOT/args.label
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    destination=ROOT/'audit.json'
    if destination.exists():
        raise FileExistsError(destination)
    protocol=load_json(EXP115/'protocol.json')
    protected=protected_inputs(protocol)
    old_placement=module_at('edge_d._exp116_reference_placement','edge_d/placement.py')
    old_policy=module_at('edge_joint._exp116_reference_lifecycle','edge_joint/lifecycle_learning.py')
    selections=historical('d_marginal_selection_static_initial.json')
    evidence=historical('physical_light_evidence.json')
    results, old_forks = [], []
    for record in selections['seeds']:
        seed=record['seed']
        prefix=EXP115/'multi'/f'seed{seed}'
        source=prefix/'episodes/test.0.last.json'
        assert protected[source.as_posix()]==record['source_sha256']
        stored=load_json(source)
        learner=matched.Learners(seed,arm='multi')
        model=torch.load(prefix/'models/last.pt',map_location='cpu',weights_only=False)
        learner.d.load_state_dict(model['state']['d'])
        env=setup_world(stored['case'],protocol)
        for period in range(1,114):
            if period>1:
                env.w.advance()
            env.w.t=(period-1)*24.
            if period not in PERIODS:
                continue
            row=stored['rows'][period-1]
            env.old=matrix(row['old_matrix'])
            if row.get('timing_audit'):
                np.testing.assert_allclose(env.w.node_demand(),row['timing_audit']['node_demand'],rtol=1e-7,atol=1e-8)
            with torch.no_grad():
                center=learner.d(env).numpy()
            baseline=training.decode_placement(learner.cfg,env,center,row['decoder_key'])
            assert np.array_equal(baseline.matrix,matrix(row['candidate_matrix']))
            results.append(dict(seed=seed,period=period,historical_mean_candidate_match=True,
                **audit_actions(env,learner,old_placement,old_policy,row)))
            if period==1:
                continue
            intervention=next(x for x in record['interventions'] if x['period']==period)
            reduced=matrix(intervention['after_matrix'])
            full=matrix(intervention['before_matrix'])
            k,n=record['stage'],record['node']
            assert np.count_nonzero(full!=reduced)==1 and full[k,n] and not reduced[k,n]
            p=estimate(env,reduced,env.w.node_demand())
            observed=next(x for x in evidence['pair_effects'] if x['name']==f'replica.{seed}.p{period}')
            old_forks.append(dict(seed=seed,period=period,stage=k,node=n,
                proxy_ADD={f:float(getattr(p,f)[k,n]) for f in ('solo_seconds','cpu_seconds','link_seconds','holding','reward')},
                historical_DELETE=observed['affected_horizons'],
                limit='Same archived layout and known demand; local full EXP122 queue snapshots were deleted. Forecast excludes actual resident-job weights. ADD is reported separately from longer DELETE measurement.'))
    restore=restore_zero_step(SEEDS[0])
    after=protected_inputs(protocol)
    assert after==protected
    code=['edge_d/placement.py','edge_d/world.py','edge_d/replica_marginal.py','edge_joint/adaptive_training.py',
          'edge_joint/lifecycle_learning.py','edge_joint/matched_service.py','scripts/exp088_run.py',__file__]
    data=dict(source_commit=BASE,history_source_commit=HISTORY,new_physical_GS=0,RL_optimizer_steps=0,
              source_SHA256=protected,code_SHA256={Path(p).as_posix():sha(Path(p)) for p in code},
              unchanged_reward_and_update_functions=unchanged_reward_and_update(),
              protected_unchanged=True,decoder_cases=results,
              historical_interventions=old_forks,restore=restore)
    destination.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(decoder_cases=len(results),history_checks=len(old_forks),physical_GS=0)))


if __name__=='__main__':
    main()
