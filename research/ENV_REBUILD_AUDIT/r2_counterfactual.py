"""Registered actual-state forks, separate terminal tails for each horizon."""
import argparse,gzip,json,hashlib
from pathlib import Path
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint import joint_branches
from edge_joint.joint_report import physical_evaluation
from scripts import exp088_run as physics,exp115_train,exp115_parallel
from scripts.exp027_cases import fork
from scripts.prepare_joint_inputs import prepare
from research.D_LEARNED.evaluate import restored
from research.ENV_REBUILD_AUDIT.physical import save,LOADED_SOURCE

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--seed',type=int,required=True);cli.add_argument('--history',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);a=cli.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);prepare();torch.set_num_threads(1)
    native.ROOT=a.output/'private';native.install('multi');exp115_parallel.plan_guard=lambda _:nullcontext()
    learner,identity=restored(a.history/f'runs/results/DST_cold_v2_4400/snapshots/{a.seed}/704.pt')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    save(a.output/'registration.json',dict(seed=a.seed,demand=20261220,indices=[200,203],anchors=[9,57,113],horizons=[2,8,16,32],max_windows=2064//2,identity=identity,execution=LOADED_SOURCE,counterfactual_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    original=physics.observation
    def full_summary(row):
        return {k:v for k,v in row.items() if k not in ('arriving_users','penalized_delays','completed_delays','placement_observation','d_observation','focal_dispatch')}
    for index in (200,203):
        records=[];busy=False;out=a.output/str(index);out.mkdir(exist_ok=False)
        case=exp115_train.make_case(20261220,'test',index)
        before=learner.hashes()
        def observe(env,sim,ctx,p,c,model,**kw):
            nonlocal busy
            prepared=original(env,sim,ctx,p,c,model,**kw)
            if busy or p not in (9,57,113):return prepared
            busy=True;actions=learner.s.actions
            try:
                def signature():
                    state=(sim.now,physics.matrix_hex(sim.deployment),[(r.id,r.index,r.destination,r.finish) for r in sim.requests],
                           [(r.outstanding(),len(r.jobs)) for r in sim.resources])
                    return hashlib.sha256(repr(state).encode()).hexdigest()
                initial_signature=signature()
                obs=[*prepared['x'],(169-p)/167]
                action,q=learner.t.act(obs,0.)[:2]
                old=physics.matrix_hex(sim.deployment);new=physics.matrix_hex(prepared['candidate'])
                for hold in (2,8,16,32):
                    arms=[]
                    for forced in (0,1):
                        e,s=fork(env,sim);s.dispatch_tags=None
                        # Each arm starts from the same live queue, destinations and RNG state.
                        with patch.object(joint_branches,'_summary',full_summary):
                            result=joint_branches._branch(e,s,deepcopy(ctx),model,c,p,hold,deepcopy(prepared),forced)
                        rows=result['rows'];result.pop('next_obs')
                        for row in rows:
                            assert abs(row['reward_raw']+10*row['e2e_penalized']+row['holding_cost']+row['switch_cost'])<1e-9
                        with gzip.open(out/f'p{p}_h{hold}_a{forced}.json.gz','wt',encoding='utf-8') as f:json.dump(result,f,default=lambda x:x.tolist() if hasattr(x,'tolist') else int(x))
                        arms.append(result)
                    assert [(r['trace_sha256'],r['requests']) for r in arms[0]['rows']]==[(r['trace_sha256'],r['requests']) for r in arms[1]['rows']]
                    delta=arms[1]['reward_sum']-arms[0]['reward_sum']
                    old_n=arms[0]['first_released_n'];assert old_n==arms[1]['first_released_n']
                    carry=-10*(arms[1]['first_released_p']-arms[0]['first_released_p'])/old_n if old_n else 0.
                    cumulative=np.cumsum([r['reward_raw']-k['reward_raw'] for k,r in zip(arms[0]['rows'],arms[1]['rows'])])+carry
                    payback=next((i+1 for i,x in enumerate(cumulative) if x>1e-8 and np.all(cumulative[i:]>1e-8)),None)
                    records.append(dict(seed=a.seed,index=index,period=p,horizon=hold,action=int(action),q=np.asarray(q).tolist(),old=old,candidate=new,factual_state_sha256=initial_signature,
                        delta_reward=delta,preceding_cohort_effect=carry,causal_delta=delta+carry,payback=payback,
                        request_count=sum(r['requests'] for r in arms[0]['rows']),
                        censored=[sum(r['censored'] for r in arm['rows']) for arm in arms],
                        terminal=[arm['terminal_backlog'] for arm in arms],
                        classification=('correct_redeploy' if action else 'missed_benefit') if delta+carry>1e-8 else ('wrong_redeploy' if action and delta+carry < -1e-8 else 'correct_keep_or_tie')))
                assert physics.matrix_hex(sim.deployment)==old
                assert signature()==initial_signature
            finally:learner.s.actions=actions;busy=False
            return prepared
        with patch.object(physics,'observation',observe):
            result=physical_evaluation(learner,case,candidate,periods=168,policy='joint')
        assert before==learner.hashes()
        save(out/'pairs.json',records);save(out/'factual.json',dict(metrics=result['metrics'],external_hashes=result['external_step_hashes']))
        print(a.seed,index,len(records),flush=True)
if __name__=='__main__':main()
