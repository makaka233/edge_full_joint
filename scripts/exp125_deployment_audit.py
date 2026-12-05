"""EXP125 fixed, zero-GS deployment audit over protected EXP124 records.

No simulator is instantiated or advanced. No physical outcome is invented from
the ideal CPU LP. The synthetic likelihood step is labelled as an interface
test and must never be reported as a policy improvement experiment.
"""
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from edge_joint.core_deployment import FoundationPlacementPolicy, foundation_cpu_inputs
from edge_joint.joint_action_design import cpu_load_certificate, decode_foundation_scores

ROOT=Path('runs/results/EXP125')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def array(value):return value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)
def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    return value


def summary(layout,state):
    x=layout.matrix;work,cpu,committed=foundation_cpu_inputs(state)
    return dict(copies=int(x.sum()),stage_copies=x.sum(1).tolist(),matrix=x.astype(int).tolist(),
                resource_used=layout.resource_used.tolist(),cpu_rho=layout.cpu_rho,
                arrival_only_rho=cpu_load_certificate(x,work,cpu)['rho'],
                all_network_arrival_lower_bound=float(work.sum()/cpu.sum()),
                irrevocable_commitment_rho_lower_bound=float(np.max(committed/(24*cpu))),
                committed_work=committed.tolist(),stage_work_rate=work.tolist(),
                overload_sum=float(layout.overload.sum()),expected_flow=layout.expected_flow.tolist(),
                expected_node_load=(layout.expected_flow.sum(0)+committed/24).tolist(),
                solve_seconds=layout.solve_seconds,objective=layout.objective,
                positive_work_stages=int((work>0).sum()),cpu_weight=layout.cpu_weight)


def main():
    torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=True);started=time.time()
    output=dict(experiment='EXP125',new_physical_GS=0,
        preregistered_panel=dict(training_seeds=[20320111,20320112],historical_row_indices=[0,167,335],
                                action_seeds=[12500,12501,12502,12503],cpu_weights=[0.,1.,4.]),
        historical_failures=[],panels=[],sources={},limitations=[
            'Ideal CPU load is a lower bound, not finish_pf stability or an E2E prediction.',
            'Zero-GS gradients below are algebraic likelihood updates, not physical reward learning.',
            'Different legal matrices may have very different link or actual scheduler performance.',
            'Mean policy is diagnostic only; registered inference remains stochastic.'])
    table_path=Path('runs/results/EXP114/resource_tables.json');table=json.loads(table_path.read_text('utf8'))
    output['sources'][str(table_path)]=digest(table_path)
    cpu=np.array([n['original_cpu'] for n in table['nodes']])
    for arm in ('B','C'):
        path=Path(f'runs/results/EXP124/raw_steps/eval.test.{arm}.20320112.gs336.jsonl')
        with path.open(encoding='utf8') as f:row=json.loads(next(f))['row']
        x=np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']),dtype=np.uint8)).reshape(28,32).astype(bool)
        work=np.array([row['demand_by_service'][s['service']]*s['original_cpu'] for s in table['stages']])
        cert=cpu_load_certificate(x,work,cpu)
        output['historical_failures'].append(dict(arm=arm,period=1,copies=int(x.sum()),matrix=x.astype(int),certificate=cert,
                demand_source='logged revealed demand_by_service, not realized future arrivals'))
        output['sources'][str(path)]=digest(path)
    for seed in (20320111,20320112):
        path=Path(f'runs/results/EXP124/macro_experience/train.B.{seed}.jsonl.gz')
        with gzip.open(path,'rt',encoding='utf8') as f:rows=[json.loads(line) for i,line in enumerate(f) if i in (0,167,335)]
        output['sources'][str(path)]=digest(path)
        actor=FoundationPlacementPolicy(seed)
        for row in rows:
            state={key:torch.tensor(value,dtype=torch.long if key.endswith('_index') else torch.float32) for key,value in row['before'].items()}
            work,caps,committed=foundation_cpu_inputs(state)
            mean=actor.sample(state,np.random.default_rng(0),deterministic=True)
            mean_layout=actor.decode(mean,state)
            panel=dict(seed=seed,world=row['world'],period=row['period'],global_gs=row['global_gs'],
                       mean_diagnostic=summary(mean_layout,state),samples=[],cpu_sensitivity=[],
                       mean_relative_std=float(mean['score'].std()),
                       stage_marginal_mean=array(mean['marginal']),stage_curvature_mean=array(mean['curvature']))
            for action_seed in (12500,12501,12502,12503):
                sampled=actor.sample(state,np.random.default_rng(action_seed));layout=actor.decode(sampled,state)
                repeated=actor.sample(state,np.random.default_rng(action_seed))
                torch.testing.assert_close(sampled['latent'],repeated['latent'],rtol=0,atol=0)
                logp=actor.log_prob(state,sampled['latent'])
                torch.testing.assert_close(logp,sampled['log_prob'],rtol=0,atol=0)
                entry=summary(layout,state);entry.update(action_seed=action_seed,
                    log_prob=float(logp.detach()),score_std=float(sampled['score'].std()),
                    mean_hamming=int(np.count_nonzero(layout.matrix!=mean_layout.matrix)),
                    critical_stage_changes=np.count_nonzero(layout.matrix!=mean_layout.matrix,axis=1).tolist(),
                    identical_training_deployment_draw=True)
                panel['samples'].append(entry)
                if action_seed==12500:
                    for beta in (0.,1.,4.):
                        candidate=decode_foundation_scores(array(sampled['score']),array(sampled['marginal']),array(sampled['curvature']),
                            array(state['stage_spec']),array(state['capacity']),work,caps,committed_work=committed,cpu_weight=beta)
                        panel['cpu_sensitivity'].append(summary(candidate,state))
                    shifted=decode_foundation_scores(array(sampled['score'])+.01,array(sampled['marginal']),array(sampled['curvature']),
                            array(state['stage_spec']),array(state['capacity']),work,caps,committed_work=committed)
                    panel['public_bias_hamming']=int(np.count_nonzero(layout.matrix!=shifted.matrix))
                    assert panel['public_bias_hamming']==0
            output['panels'].append(panel)
    output['seconds']=time.time()-started
    output['passed_structural_checks']=all(p['public_bias_hamming']==0 for p in output['panels']) and all(x['certificate']['rho']>1 for x in output['historical_failures'])
    target=ROOT/'deployment_zero_gs.json';target.write_text(json.dumps(serial(output),ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(path=str(target),seconds=output['seconds'],new_physical_GS=0,
        historical_rho=[x['certificate']['rho'] for x in output['historical_failures']],
        copies=[x['copies'] for p in output['panels'] for x in p['samples']],
        rho=[round(x['cpu_rho'],4) for p in output['panels'] for x in p['samples']],
        max_solve=max(x['solve_seconds'] for p in output['panels'] for x in p['samples']))))


if __name__=='__main__':main()
