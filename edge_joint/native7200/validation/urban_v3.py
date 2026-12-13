"""V3. Lock all actions before generating either test tape."""
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from edge_d.bounded_density import BoundedDensityHead
from edge_d.density_head import DensityHead
from .environment_b import dump, table
from .environment_b_design import resources, legal
from .environment_b_pair import S_FILE, S_SHA, require
from .urban_graph_audit import fingerprint
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_score_physics import _runtime
from .urban_value import (PROJECT, RESULTS, TEST, SEEDS, ROOT as OLD, city_profile, cold,
                          digest, execute, metadata, proposal, provenance, run_group)
from .urban_value_holdout import SEAL, sealed_models
from .urban_v3_step import fit


ROOT = RESULTS/'URBAN_D_VALUE_V3_20261213'
POLICIES = 'IAB'


def identity(source):
    info = provenance(source)
    here = Path(__file__).parent
    files = [here/name for name in ('urban_v3.py','urban_v3_step.py','urban_step_review.py')]
    files += [PROJECT/'edge_d/row_policy.py', PROJECT/'edge_d/bounded_density.py',
              PROJECT/'research'/ROOT.name/'PROTOCOL.md']
    info['source_sha256'].update({f.relative_to(PROJECT).as_posix():digest(f) for f in files})
    info.update(planned_gs=96, train_gs_reused=16, new_train_gs=0, head='bounded mean, exact sample',
                trial_seal=SEAL, policies=list(POLICIES), registered_gaps=BoundedDensityHead.gaps,
                inference_limit_s=15, reference='V2 generated no holdout data')
    return info


def repeat_ok(first, second):
    return (first['status']==second['status']=='CERTIFIED'
            and all(first[k]==second[k] for k in ('latent_sha256','objective','matrix_sha256')))


def bounded(out, hw, learners, scores):
    """Accept the first uniform level with two certified and identical runs per policy."""
    for level, gap in enumerate(BoundedDensityHead.gaps):
        history = []
        for repeat in (1,2):
            def solve(k):
                head = BoundedDensityHead(*resources(hw),gap)
                try:
                    a = proposal(learners[k],scores[k],head,None)
                except RuntimeError:
                    if head.certificate.get('solver_status')!=1:
                        raise
                    a = None
                cert = dict(**head.certificate, seed=k[0], policy=k[1], repeat=repeat,
                            latent_sha256=sha256((scores[k]-learners[k][2].offset).numpy()).hexdigest(),
                            matrix_sha256=sha256(a.solution.matrix).hexdigest() if a else None)
                return cert, a

            # Avoid solver worker lifetimes overlapping the native engine pool on Windows.
            pairs = {k:solve(k) for k in scores}
            records = {k:c for k,(c,_) in pairs.items()}
            dump(out/f'level{level}_pass{repeat}.json',list(records.values()))
            print('MEAN_CHECK',gap,repeat,[(k,r['status'],r['gap'],r['seconds'])
                                          for k,r in records.items()],flush=True)
            if not all(c['status']=='CERTIFIED' for c in records.values()):
                break
            history.append(pairs)
        if len(history)==2 and all(repeat_ok(history[0][k][0],history[1][k][0]) for k in scores):
            return gap, history[0]
    raise RuntimeError('No common certified repeatable mean tier. Physical execution blocked.')


@torch.no_grad()
def lock(out, hw, state, learners):
    before = {k:fingerprint(l[0]) for k,l in learners.items()}
    forward = []
    scores = {}
    for k,l in learners.items():
        t = time.perf_counter()
        scores[k] = l[0].scores(state).double()
        forward.append(time.perf_counter()-t)
    gap, means = bounded(out,hw,learners,scores)
    exact = DensityHead(*resources(hw))
    comparison = json.loads((OLD/'holdout/solve1.json').read_bytes())
    initial = means[15,'I'][0]
    require(initial['latent_sha256']==comparison['latent_sha256']
            and initial['objective']<=comparison['objective']<=initial['upper_bound']+1e-4,
            'Known V2 optimum outside bound')
    actions = {}
    for i,(_,_,key) in enumerate(TEST):
        group = {}
        for (seed,label),learner in learners.items():
            k = (seed,label)
            cert, mean = means[k]
            for mode,draw in (('mean',None),('sample',820000+i)):
                name = f's{seed}_{label}_{mode}'
                a = mean if draw is None else proposal(learner,scores[k],exact,draw)
                tag = metadata(learner,a,seed,int(label!='I'),mode,draw)
                x = a.solution.matrix
                require(legal(x,hw) and before[k]==tag['model'], 'Action or policy drift')
                tag.update(policy=label, mean_gap_bits=int((mean.solution.matrix!=x).sum()),
                           action_sha256=sha256(x).hexdigest(),
                           solver_upper_bound=a.solution.upper_bound,
                           solver_gap=cert['gap'] if draw is None else 0.)
                group[name]=dict(tag=tag,hex=np.packbits(x).tobytes().hex())
        actions[str(key)]=group
    plan = dict(gap=gap, evidence=[a for a,_ in means.values()], actions=actions,
                v2_exact_reference_equal=initial['matrix_sha256']==comparison['matrix_sha256'],
                v2_reference_loss=comparison['objective']-initial['objective'],
                forward_seconds=forward)
    dump(out/'locked.json',plan)
    return plan


def unpack(plan,hw):
    require(plan['gap'] in BoundedDensityHead.gaps and set(plan['actions'])=={str(d) for _,_,d in TEST},
            'Unregistered plan')
    certs = {(c['seed'],c['policy']):c for c in plan['evidence']}
    require(len(certs)==6,'Missing mean certificate')
    ready = []
    for i,case in enumerate(TEST):
        saved = plan['actions'][str(case[2])]
        actions,tags = {},{}
        for s in SEEDS:
            for p in POLICIES:
                cert = certs[s,p]
                require(cert['status']=='CERTIFIED' and cert['requested_gap']==plan['gap'],
                        'Unexpected precision')
                for mode,draw in (('mean',None),('sample',820000+i)):
                    name = f's{s}_{p}_{mode}'
                    tag = saved[name]['tag']
                    x = np.unpackbits(np.frombuffer(bytes.fromhex(saved[name]['hex']),'u1'))
                    x = x.reshape(28,32).astype(bool)
                    require(legal(x,hw) and sha256(x).hexdigest()==tag['action_sha256']
                            and (s,p,mode,draw)==(tag['seed'],tag['policy'],tag['mode'],tag['draw'])
                            and tag['replicas']==x.sum(), 'Invalid locked action')
                    if mode=='mean':
                        require(tag['action_sha256']==cert['matrix_sha256'] and
                                tag['objective']==cert['objective'], 'Mean identity')
                    actions[name],tags[name]=x,tag
        require(actions.keys()==saved.keys(),'Extra action')
        ready.append((case,actions,tags))
    return ready


INTERRUPTED = '0231d57fb9a28ef04a85f44640389b73da5e4ac67190bb03d016efe58041d879'


def load_interrupted(info):
    prior = ROOT/'run'
    seal = json.loads(_sealed(ROOT/'interrupted.json',INTERRUPTED))
    require(seal['physical_gs']==0 and not (prior/'20271402').exists()
            and {p.name for p in (prior/'20271401').iterdir()}=={'plans.json','input.json','requests.npy'}
            and all(digest(prior/k)==h for k,h in seal['hashes'].items()), 'Different interrupted run')
    old = json.loads((prior/'identity.json').read_bytes())
    drivers = {'edge_joint/native7200/validation/'+x+'.py' for x in ('prototype_city','urban_v3')}
    require(old['commit']==seal['source'] and old['physics']==info['physics']
            and all(old[k]==info[k] for k in ('torch','numpy','python','scipy','torch_threads'))
            and all(k in drivers or info['source_sha256'][k]==h for k,h in old['source_sha256'].items()),
            'Different physical runtime')
    gate = json.loads((prior/'gate.json').read_bytes())
    plan = json.loads(_sealed(prior/'locked.json',gate['sha256']))
    require(gate['status']=='LOCKED' and gate['gap']==plan['gap'] and gate['planned_gs']==96,
            'Wrong frozen gate')
    return prior/'locked.json'


def experiment(out, locked_only=False):
    torch.set_num_threads(1)
    start = time.perf_counter()
    city = city_profile()
    hw = city['hardware']
    state = cold(hw)
    lib,w,source = _runtime(json.loads(_sealed(STUDY/'receipt.json',RECEIPT_SHA)),city)
    info = identity(source)
    dump(out/'identity.json',info)
    if locked_only:
        path = load_interrupted(info)
    else:
        old = sealed_models(info,state)
        learners = fit(out,old,hw,state,info['commit'])
        trained = time.perf_counter()
        lock(out,hw,state,learners)
        path = out/'locked.json'
    stamp = digest(path)
    plan = json.loads(path.read_bytes())
    groups = unpack(plan,hw)
    locked = time.perf_counter()
    dump(out/'gate.json',dict(status='LOCKED',commit=info['commit'],sha256=stamp,
                             gap=plan['gap'],planned_gs=96,forward_seconds=plan['forward_seconds'],
                             interrupted=INTERRUPTED if locked_only else None,
                             replay_s=0 if locked_only else trained-start,
                             certify_s=0 if locked_only else locked-trained))
    print('LOCKED',stamp,plan['gap'],flush=True)

    def group(case,n,actions):
        require(digest(path)==stamp and n==4 and len(actions)==12,'Wrong holdout')
        return run_group(out/str(case[2]),city,lib,w,*case,n,actions)

    rows = []
    for case,actions,tags in groups:
        rows.extend(execute(group,case,4,actions,tags))
        if locked_only and case==TEST[0]:
            for f in ('requests.npy','input.json','plans.json'):
                require(digest(out/str(case[2])/f)==digest(path.parent/str(case[2])/f),
                        'First input or layout changed')
    table(out/'summary.csv',rows)
    unique = {r['request_sha256']:r['arrived'] for r in rows}
    require(len(rows)==24 and len(unique)==2 and sum(r['gs'] for r in rows)==96
            and digest(path)==stamp and digest(S_FILE)==S_SHA and sha256(w).hexdigest()==source['scheduler']['s24']
            and digest(PROJECT/source['dll'])==source['dll_sha256'] and info==identity(source),
            'Unexpected budget, data or runtime change')
    result = dict(commit=info['commit'],status='VERIFIED_PHYSICS',test_gs=96,
                  reused_train_gs=16,new_train_gs=0,B_updates=0 if locked_only else 2,
                  A_replays=0 if locked_only else 2,S_updates=0,T_updates=0,
                  distinct=sum(unique.values()),scored=sum(r['arrived'] for r in rows),
                  max_work_error=max(r['max_work_error'] for r in rows),
                  max_capacity_error=max(r['max_capacity_error'] for r in rows),
                  seconds=time.perf_counter()-start,physical_and_checks_s=time.perf_counter()-locked)
    dump(out/'receipt.json',dict(**result,hashes={p.relative_to(out).as_posix():digest(p)
         for p in sorted(out.rglob('*')) if p.is_file()}))
    print('RESULT',result,flush=True)


def run(out, locked_only=False):
    require(out.parent==ROOT.resolve(), 'Expected a fresh V3 run under '+str(ROOT))
    out.mkdir(parents=True,exist_ok=False)
    try:
        experiment(out,locked_only)
    except Exception:
        dump(out/'failure.json',dict(trace=traceback.format_exc()))
        raise
