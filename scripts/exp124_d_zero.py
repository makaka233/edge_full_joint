"""Zero-GS deployment controllability and solver timing on recorded real states."""
import gzip,json,time
from pathlib import Path
import numpy as np
import torch
from edge_joint.core_deployment import PairPlacementPolicy,exact_layout_scores,matrix_hamming
from edge_joint.joint_action_design import decode_scores

ROOT=Path('runs/results/EXP124')

def run():
    ROOT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    source=Path('runs/results/EXP123/macro_experience/train.J0.20310111.jsonl.gz')
    states=[]
    with gzip.open(source,'rt',encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            state={name:torch.tensor(v,dtype=torch.long if name.endswith('_index') else torch.float32) for name,v in row['before'].items()}
            states.append((row['world'],row['period'],state))
            if len(states)==10:break
    assert len(states)==10
    net=PairPlacementPolicy(seed=20310411);rng=np.random.default_rng(20310411)
    records=[];failed=[];means=[]
    for world,period,state in states:
        tick=time.perf_counter();action=net.sample(state,rng);actor_seconds=time.perf_counter()-tick
        try:
            tick=time.perf_counter();sample=net.decode(action['score'],state,time_limit=30.);seconds=time.perf_counter()-tick
            tick=time.perf_counter();mean=net.decode(action['mean'],state,time_limit=30.);mean_seconds=time.perf_counter()-tick
            records.append(dict(world=world,period=period,actor_seconds=actor_seconds,sample_solver_seconds=seconds,mean_solver_seconds=mean_seconds,
                sample_copies=int(sample.matrix.sum()),mean_copies=int(mean.matrix.sum()),hamming=matrix_hamming(sample.matrix,mean.matrix),
                mean_min=float(action['mean'].detach().min()),mean_max=float(action['mean'].detach().max()),mean_std=float(action['mean'].detach().std()),
                log_prob=float(action['log_prob'].detach()),solver_status=sample.solver_status,mip_gap=sample.mip_gap,
                mean_matrix=mean.matrix.astype(int).tolist(),sample_matrix=sample.matrix.astype(int).tolist()))
            means.append(mean.matrix)
        except Exception as ex:
            failed.append(dict(world=world,period=period,error=repr(ex),seconds=time.perf_counter()-tick))
        (ROOT/'d_zero_benchmark_progress.json').write_text(json.dumps(dict(completed=len(records),failures=failed,records=records),indent=2),encoding='utf8')
        print('D zero-GS',period,'completed',len(records),'failures',len(failed),flush=True)
    spec=states[0][2]['stage_spec'].numpy();capacity=states[0][2]['capacity'].numpy();targets=[]
    for seed in (20261113,20261117):
        p4=Path(f'runs/results/comparison_evaluation/static_placement/solutions/baseline/seed{seed}/solution.json')
        matrix=np.asarray(json.loads(p4.read_text(encoding='utf8'))['matrix'],dtype=bool)
        p1=Path(f'runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.proposed.{seed}/summary.json')
        old=json.loads(p1.read_text(encoding='utf8'))['rows'][0]['active_matrix']
        initial=np.unpackbits(np.frombuffer(bytes.fromhex(old),dtype=np.uint8)).reshape(28,32).astype(bool)
        for label,target in [('P4',matrix),('mature_initial_D',initial)]:
            tick=time.perf_counter();result=decode_scores(exact_layout_scores(target),spec,capacity,time_limit=30.)
            assert np.array_equal(target,result.matrix)
            targets.append(dict(seed=seed,label=label,copies=int(target.sum()),hamming=0,seconds=time.perf_counter()-tick,
                objective_gap_identity='f(X*)-f(Y)=Hamming(X*,Y) for every feasible Y'))
    result=dict(physical_GS=0,source=str(source),not_independent_generalization=True,actor_parameter_count=net.parameter_count(),
        seed=20310411,sigma=.5,sample_distribution='896 independent Gaussian scores with learned shared pairwise mean',
        records=records,failures=failed,sign_target_recovery=targets,
        cross_state_mean_matrix_hamming=[matrix_hamming(means[0],x) for x in means] if means else [],
        verdict='All solver results exact and legal; this is interface evidence, not learned physical improvement' if not failed else 'Explicit solver failures; no fallback used')
    (ROOT/'d_zero_benchmark.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    assert not failed,failed
    return result

if __name__=='__main__':run()
