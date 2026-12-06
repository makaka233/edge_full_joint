"""One registered continuous D credit A/B and matched frozen evaluation."""
from contextlib import contextmanager
from datetime import datetime, timedelta
import argparse
import math
from pathlib import Path
import statistics
import subprocess
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from edge_d import placement
from edge_d.world import stable_seed
from edge_joint import adaptive_training as at, matched_service as ms
from edge_joint.adaptive_storage import run_lock
from edge_joint.placement_state import execution_feedback
from scripts import exp128_run as core


ROOT=Path('runs/results/EXP129')
SOURCE='463e3efa3f3b4061c60d421d0f6ba07b0cec8491'
EXECUTION='850e10e282979ebc911cb8c6a1bc2f04f65eb35c'
PROTOCOL=Path('research/EXP129/PROTOCOL.md')
SEED=20360129
JOBS=(('A','accepted-ipw',None),('B','joint-proposals',None),
      ('initial','joint-proposals',('A','initial.pt')),('eval_A','accepted-ipw',('A','last.pt')),
      ('eval_B','joint-proposals',('B','last.pt')))


@contextmanager
def bounded_solvers(plan):
    seconds=plan['lp_mip_seconds']
    with (
        patch.object(placement,'linprog',core.capped_solver(placement.linprog,seconds)),
        patch.object(placement,'milp',core.capped_solver(placement.milp,seconds)),
    ):
        yield


def enumerable_cases():
    """Exact expected gradients and variances for a Bernoulli proposal."""
    theta=.3
    value=lambda logit: 1/(1+math.exp(-logit))
    d=value(theta)
    a=np.array([1.-d,d])
    score=np.array([-d,1.-d])
    keep=np.array([1.,1.])
    deploy=np.array([3.,6.])
    outputs=[]
    experiments=(
        ('candidate_dependent',(.9,.1),(2.,2.)),
        ('uniform_half',(.5,.5),(2.,2.)),
        ('all_keep',(0.,0.),(2.,2.)),
        ('all_deploy',(1.,1.),(2.,2.)),
        ('rare_accept',(.001,.002),(2.,2.)),
        ('candidate_dependent_baseline',(.9,.1),(0.,4.)),
    )
    for label,propensity,baseline in experiments:
        p=np.array(propensity)
        baseline=np.array(baseline)
        rewards=(1.-p)*keep+p*deploy
        objective=lambda x: (1.-value(x))*rewards[0]+value(x)*rewards[1]
        h=1.e-5
        exact=(objective(theta+h)-objective(theta-h))/(2*h)
        g_keep=score*(keep-baseline)
        g_deploy=score*(deploy-baseline)
        b=float(a@((1.-p)*g_keep+p*g_deploy))
        b_variance=float(a@((1.-p)*g_keep**2+p*g_deploy**2)-b*b)
        raw=dict(case=label,proposal_probabilities=a.tolist(),adoption=p.tolist(),keep=keep.tolist(),
                 deploy=deploy.tolist(),baseline=baseline.tolist(),direct_derivative=float(exact),
                 joint_gradient=b,joint_variance=b_variance)
        if (p>0).all():
            accepted=float(a@g_deploy)
            raw.update(ipw_gradient=accepted,ipw_variance=float(a@(g_deploy**2/p)-accepted**2),
                       forced_install_no_baseline_gradient=float(d*(1-d)*(deploy[1]-deploy[0])))
        else:
            raw.update(ipw_gradient=None,ipw_variance=None,forced_install_no_baseline_gradient=None)
        outputs.append(raw)
    return outputs


def protection():
    items=core.protected()
    root=Path('runs/results/EXP128/registered')
    keys=(root/'results.json',root/'protocol.json',root/'report.json')
    items.update({p.as_posix():core.sha(p) for p in keys})
    report=core.read(root/'report.json')
    for label, arm in report['arms'].items():
        old=arm['result']
        expected=dict(old['checkpoint_sha256'],**report['raw_SHA256'][label])
        expected['resume.g16.pkl']=old['resume_sha256']
        for filename, sha in expected.items():
            file=root/label/filename
            actual=core.sha(file)
            if actual!=sha:
                raise ValueError(f'EXP128 historical artifact differs: {file}')
            items[file.as_posix()]=actual
    return items


def registration():
    def case(part, slots, split):
        key=lambda name: stable_seed('EXP129-registered',SEED,part,name)
        return dict(id=f'EXP129.{part}',seed=SEED,part=part,index=0,slots=slots,split=split,
                    population=key('population'),scene=key('scene'),decoder=key('decoder'),traffic=key('traffic'),
                    lifecycle=dict(plan_seed=key('plan'),mode='stable',offset=47))
    train=case('train',64,'train')
    holdout=case('independent-evaluation',32,'holdout')
    historical=set()
    for path in (core.REF/'protocol.json',Path('runs/results/EXP128/registered/protocol.json')):
        proto=core.read(path)
        for c in proto.get('cases',[proto.get('case')]):
            historical.update([c['population'],c['scene'],c['decoder'],c['traffic'],c['lifecycle']['plan_seed']])
    new=[c[f] for c in (train,holdout) for f in ('population','scene','decoder','traffic')]+[
        c['lifecycle']['plan_seed'] for c in (train,holdout)]
    assert len(new)==len(set(new)) and not (set(new)&historical)
    files=subprocess.check_output(['git','diff','--name-only',SOURCE,'HEAD','--','edge_joint','scripts',
                                   'tests','research/EXP129'],text=True).splitlines()
    files=sorted(set(files)|{'edge_joint/lifecycle_learning.py','edge_joint/matched_service.py',
                             'edge_joint/versioned_timing.py','edge_joint/constrained_timing.py'})
    return dict(experiment='EXP129',base=SOURCE,exp128_execution=EXECUTION,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=core.sha(PROTOCOL),source_sha256={p:core.sha(p) for p in files},
        train_seed=SEED,configuration_seed=core.CONFIGURATION_SEED,train=train,independent=holdout,
        candidate=core.read(core.REF/'protocol.json')['candidate'],physical_limit=224,arm_limit=64,
        lp_mip_seconds=10,max_seconds_per_GS=30,threads=1)


def preflight(plan):
    from scripts.exp128_report import read_lines
    speed=statistics.median(r['pilot_seconds'] for arm in ('EXP116','EXP128') for r in
                            read_lines(Path('runs/results/EXP128/registered')/arm/'raw.jsonl'))
    estimate=math.ceil(1.5*plan['physical_limit']*speed+45)
    learners=[ms.Learners(SEED,arm='multi',execution_feedback=True,configuration_seed=core.CONFIGURATION_SEED)
              for _ in range(2)]
    assert ms.digest(learners[0].state())==ms.digest(learners[1].state())
    assert all(not opt.state for l in learners for opt in (l.dopt,l.s.optimizer,l.t.optimizer,l.gopt))
    ms.ROOT=ROOT/'preflight_plan'
    env=ms._world(plan['train'],plan['candidate'])
    elapsed=[]
    previous=None
    with torch.no_grad(), bounded_solvers(plan):
        for l in learners:
            for _ in range(3):
                start=time.perf_counter()
                fx=execution_feedback(env,None,env.w.node_demand(),0)
                mean=l.d.mean_from_features(l.d.features(env),fx)
                matrix=at.decode_placement(l.cfg,env,mean.numpy(),plan['train']['decoder']).matrix
                if previous is not None:np.testing.assert_array_equal(matrix,previous)
                previous=matrix
                elapsed.append((time.perf_counter()-start)*1000)
    assert matrix.shape==(28,32) and matrix.any(1).all() and np.all(matrix.T@env.spec<=env.capacity+1e-8)
    return dict(plan=plan,elapsed_estimate_seconds=estimate,estimated_end=(
                datetime.now(core.SHANGHAI)+timedelta(seconds=estimate)).isoformat(),
                frozen_exp128_median_seconds_per_GS=speed,zero_GS_decoder_milliseconds=statistics.median(elapsed),
                initialization=learners[0].hashes(),small_cases=enumerable_cases())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('preflight','run'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    plan=registration()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.command=='preflight':
        protection()
        check=preflight(plan)
        core.write(ROOT/'preflight.json',check)
        for key in ('elapsed_estimate_seconds','estimated_end','frozen_exp128_median_seconds_per_GS',
                    'zero_GS_decoder_milliseconds'):
            print(key,check[key])
        return
    with run_lock(ROOT):
        sealed=core.read(ROOT/'preflight.json')
        assert sealed['plan']==plan,'Execution source differs from preflight'
        before=protection()
        run=ROOT/'registered'
        run.mkdir(exist_ok=False)
        core.write(run/'protocol.json',plan)
        core.write(run/'preflight.json',sealed)
        results={}
        planned=sum(64 if which is None else 32 for _,_,which in JOBS)
        assert planned==plan['physical_limit']
        with bounded_solvers(plan):
            for label,rule,which in JOBS:
                path=run/label
                path.mkdir()
                ms.ROOT=path
                case=plan['independent' if which is not None else 'train']
                arm_plan=dict(plan,case=case,arm_limit=case['slots'],request_scores=which is not None)
                try:
                    if which is not None:
                        file=run.joinpath(*which)
                        assert core.sha(file)==results[which[0]]['checkpoint_sha256'][which[1]]
                    else:
                        file=None
                    result=core.train_arm(True,arm_plan,path,credit_rule=rule,frozen_checkpoint=file)
                    if which is None and result['initial']!=sealed['initialization']:
                        raise AssertionError('Initial learning state differs from registered initialization')
                    results[label]=result
                    print(label,result['attempted'],round(result['seconds'],2),flush=True)
                except Exception as error:
                    failure=dict(type=type(error).__name__,error=str(error),trace=traceback.format_exc())
                    core.write(path/'failure.json',failure)
                    results[label]=failure
                    break
                finally:
                    core.write(run/'results.json',results)
        assert protection()==before
        core.write(run/'protected_sha256.json',before)
        if len(results)!=len(JOBS) or any('error' in r for r in results.values()):
            raise SystemExit('Registered sequence stopped. See preserved failure and budget records.')


if __name__=='__main__':
    main()
