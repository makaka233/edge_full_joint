"""Compare causal D/T policies on unchanged physical costs with a common fixed scheduler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_ZERO_FRONTIER.attainable import delay_scenarios, make_layouts
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare


PROTOCOL = json.loads(Path(__file__).with_name('opportunity_protocol.json').read_text())
CAPS = (6., 10.5, 13.5)


def write_json(path, value):
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    draft.replace(path)


def demand_digest(env):
    # Cache only values that are functions of today's observed inputs, never future rows.
    digest = hashlib.sha256()
    for value in (env.w.node_demand(), env.w.nodes, env.w.stages, env.w.path_seconds_per_mbit,
                  env.capacity, env.spec):
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def current_loss(env, matrix, steps):
    demand = env.w.node_demand()
    delay = 0.
    for col,chain in enumerate(env.c.services):
        suffix = np.zeros((steps.shape[1], env.N))
        for stage in reversed(chain):
            cost = steps[stage] + suffix[:,None,:]
            suffix = np.where(matrix[stage][None,None,:],cost,np.inf).min(axis=2)
        initial_radio = env.w.stages[chain[0],1] / env.w.nodes[:,3]
        delay += float((suffix.mean(axis=0) + initial_radio) @ demand[:,col])
    delay /= max(float(demand.sum()), 1e-12)
    return env.cost['delay_weight']*delay + env.cost['holding_weight']*footprint(env,matrix)


class PhysicalPlacement:
    def __init__(self, design, mode, cache):
        self.design, self.mode, self.cache = design, mode, cache
        self.adopt = False
        self.events = []
        self.opening = None

    def propose(self, env, unused, period):
        if period > 1 and (self.mode=='fixed' or (period-1)%8):
            self.adopt=False
            return env.old
        key = demand_digest(env)
        if key not in self.cache:
            self.cache[key] = make_layouts(env,caps=CAPS,scenarios=12,temperature=.015)
        matrix = self.cache[key][self.design][0]
        if period==1:
            self.opening = matrix_hex(matrix)
            self.adopt=True
            return matrix
        steps=delay_scenarios(env.w,12)
        gain=current_loss(env,env.old,steps) - current_loss(env,matrix,steps)
        fee=switch_cost(env,env.old,matrix)
        horizon=min(8,169-period)
        changed=not np.array_equal(matrix,env.old)
        self.adopt=changed and (self.mode=='refresh' or horizon*gain>fee)
        self.events.append(dict(period=period,observed_input_sha256=key,proposal=matrix_hex(matrix),
                                current=matrix_hex(env.old),different=changed,adopt=bool(self.adopt),
                                estimated_reward_per_window=float(gain),switch_fee=float(fee),hold=horizon))
        return matrix

    def act(self, observation, epsilon):
        if epsilon:
            raise ValueError('Timing must be deterministic')
        return (int(self.adopt),)


def csv_rows(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, spec, split, name, design, mode, cache):
    seed,part,index=spec
    folder=root/split/str(index)/name
    if (folder/'summary.json').is_file():
        return json.loads((folder/'summary.json').read_text())
    folder.mkdir(parents=True,exist_ok=True)
    case=exp115_train.make_case(seed,part,index,h=168)
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    learner=native.Learners(20261113)
    controller=PhysicalPlacement(design,mode,cache)
    with ExitStack() as patches:
        patches.enter_context(patch.object(learner.t,'act',controller.act))
        patches.enter_context(patch.object(learner.s,'observe_dispatch',None,create=True))
        patches.enter_context(policy_context(learner,DispatchWeights()))
        result=physical_evaluation(learner,case,candidate,periods=168,placement_transform=controller.propose,
                                   allow_training_demand=split=='train')
    m=result['metrics']
    rows=[]
    for r,ext in zip(result['rows'],result['external_step_hashes'],strict=True):
        rows.append(dict(period=r['period'],requests=r['requests'],raw_reward=r['reward_raw'],
                         penalized_ms=1000*r['e2e_penalized'],action=r['action'],
                         matrix=r['active_matrix'],holding=r['holding_cost'],switch=r['switch_cost'],
                         censored=r['censored'],dropped=r['drops'],backlog_out=r['backlog_out'],
                         external_sha256=ext,request_sha256=r['trace_sha256']))
    changes=sum(a['matrix']!=b['matrix'] for a,b in zip(rows,rows[1:]))
    actual={r['period'] for r in rows if r['action']=='REDEPLOY'}
    if (actual!={e['period'] for e in controller.events if e['adopt']} or changes!=len(actual) or
            rows[0]['matrix']!=controller.opening or len(rows)!=168 or result['new_T_updates'] or
            abs(sum(r['holding']+r['switch'] for r in rows)-m['total'])>1e-8):
        raise ValueError('Physical deployment or accounting differs from the registered controller')
    row=dict(split=split,case=index,case_seed=seed,arm=name,design=design,mode=mode,
             trace=result['trace_hash'],external=hashlib.sha256('\n'.join(result['external_step_hashes']).encode()).hexdigest(),
             initial_matrix=controller.opening,requests=m['requests'],periods=len(rows),reward=m['reward'],
             mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],fee=m['total'],holding=m['holding'],
             switching=m['switch'],initial=m['initial'],changed=changes,severe=m['severe'],
             censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'])
    csv_rows(folder/'windows.csv',rows)
    write_json(folder/'decisions.json',controller.events)
    write_json(folder/'summary.json',row)
    print(split,index,name,round(row['reward'],5),round(row['mean_ms'],3),changes,flush=True)
    return row


def run_case(task):
    root,spec,split,selected=task
    torch.set_num_threads(1)
    native.install('multi')
    if split=='train':
        arms=[(name,name,'fixed') for name in PROTOCOL['static_candidates']]
    else:
        arms=[('fixed_cap10.5','cap10.5','fixed')]
        if selected!='cap10.5':
            arms.append(('fixed_selected',selected,'fixed'))
        arms.extend((name,selected,mode) for name,mode in [('refresh_every_8','refresh'),('gate_every_8','gate')])
    with TemporaryDirectory(dir=root) as tmp, patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
        native.ROOT=Path(tmp)/'plans'
        cache={}
        rows=[evaluate(root,spec,split,name,design,mode,cache) for name,design,mode in arms]
    if len({(r['requests'],r['trace'],r['external']) for r in rows})!=1:
        raise ValueError('Unmatched physical demand between policies')
    if split=='blind' and len({r['initial_matrix'] for r in rows if r['design']==selected})!=1:
        raise ValueError('Dynamic and selected static policies started with different matrices')
    return rows


def verify(root):
    selection=json.loads((root/'selection.json').read_text())
    if json.loads((root/'registration.json').read_text())!=PROTOCOL:
        raise ValueError('Archived design differs from its preregistration')
    physical=[]
    for split,cases in (('train',PROTOCOL['training']),('blind',PROTOCOL['blind'])):
        for seed,part,index in cases:
            by_arm={}
            seen_hashes=None
            expected=(set(PROTOCOL['static_candidates']) if split=='train'
                      else {'fixed_cap10.5','refresh_every_8','gate_every_8'})
            if split=='blind' and selection['selected']!='cap10.5':
                expected.add('fixed_selected')
            for path in sorted((root/split/str(index)).glob('*/summary.json')):
                summary=json.loads(path.read_text())
                with (path.parent/'windows.csv').open() as f:
                    rows=list(csv.DictReader(f))
                decisions=json.loads((path.parent/'decisions.json').read_text())
                if [int(r['period']) for r in rows]!=list(range(1,169)):
                    raise ValueError(f'Incomplete period sequence in {path}')
                keys=[(r['external_sha256'],r['request_sha256'],r['requests']) for r in rows]
                if seen_hashes is not None and keys!=seen_hashes:
                    raise ValueError(f'Physical request pairing failed at {path}')
                seen_hashes=keys
                count=sum(int(r['requests']) for r in rows)
                values=dict(reward=np.mean([float(r['raw_reward']) for r in rows]),
                            mean_ms=sum(float(r['penalized_ms'])*int(r['requests']) for r in rows)/count,
                            fee=sum(float(r['holding'])+float(r['switch']) for r in rows),
                            changed=sum(a['matrix']!=b['matrix'] for a,b in zip(rows,rows[1:])),
                            severe=sum(float(r['raw_reward'])<=-20 for r in rows),
                            censored=sum(int(r['censored']) for r in rows),
                            dropped=sum(int(r['dropped']) for r in rows), requests=count)
                for field,value in values.items():
                    if not np.isclose(summary[field],value,rtol=1e-9,atol=1e-8):
                        raise ValueError(f'Archival {field} failed at {path}')
                expected_decisions=list(range(9,169,8)) if summary['mode']!='fixed' else []
                if [e['period'] for e in decisions]!=expected_decisions:
                    raise ValueError(f'Unregistered decision epoch at {path}')
                for event in decisions:
                    p=event['period']; advance=event['different'] and (summary['mode']=='refresh' or
                        event['hold']*event['estimated_reward_per_window']>event['switch_fee'])
                    if (advance!=event['adopt'] or (rows[p-1]['action']=='REDEPLOY')!=advance or
                            rows[p-1]['matrix']!=(event['proposal'] if advance else rows[p-2]['matrix'])):
                        raise ValueError(f'Archived controller action differs at {path} period {p}')
                by_arm[summary['arm']]=summary
                physical.append(summary)
            if set(by_arm)!=expected:
                raise ValueError(f'Missing or unexpected arms on case {index}')
            if split=='blind' and len({r['initial_matrix'] for r in by_arm.values() if r['design']==selection['selected']})!=1:
                raise ValueError(f'Blind dynamic policies did not share initial deployment on {index}')
    means={name:np.mean([r['reward'] for r in physical if r['split']=='train' and r['arm']==name])
           for name in PROTOCOL['static_candidates']}
    if max(means,key=means.get)!=selection['selected']:
        raise ValueError('Registered training objective did not select this reference')
    receipt=dict(physical_runs=len(physical), physical_windows=168*len(physical), paired_cases=4,
                 training_only_selection=selection['selected'], registration_sha256=hashlib.sha256(
                     (root/'registration.json').read_bytes()).hexdigest())
    write_json(root/'verification.json',receipt)
    print('Verified',receipt,flush=True)


def run(root, workers):
    prepare()
    root.mkdir(parents=True,exist_ok=True)
    registered=root/'registration.json'
    if registered.exists() and json.loads(registered.read_text())!=PROTOCOL:
        raise ValueError('Output registered a different design')
    write_json(registered,PROTOCOL)
    with ProcessPoolExecutor(max_workers=workers) as jobs:
        train=[r for rr in jobs.map(run_case,[(root,s,'train',None) for s in PROTOCOL['training']]) for r in rr]
        means={name:float(np.mean([r['reward'] for r in train if r['arm']==name])) for name in PROTOCOL['static_candidates']}
        selected=max(means,key=means.get)
        selection=dict(selected=selected,training_mean_raw_reward=means)
        if (root/'selection.json').exists() and json.loads((root/'selection.json').read_text())!=selection:
            raise ValueError('Frozen training-only selection changed')
        write_json(root/'selection.json',selection)
        blind=[r for rr in jobs.map(run_case,[(root,s,'blind',selected) for s in PROTOCOL['blind']]) for r in rr]
    csv_rows(root/'physical_runs.csv',train+blind)
    deltas=[]
    for s in PROTOCOL['blind']:
        rows=[r for r in blind if r['case']==s[2]]
        static=next(r for r in rows if r['mode']=='fixed' and r['design']==selected)
        for r in rows:
            deltas.append(dict(case=s[2],arm=r['arm'],reference=static['arm'],
                               **{k:r[k]-static[k] for k in ('reward','mean_ms','p99_ms','fee','changed','severe','censored','dropped','terminal')}))
    csv_rows(root/'blind_minus_selected_static.csv',deltas)
    write_json(root/'finished.json',dict(selection=selection,physical_runs=len(train+blind),physical_windows=168*len(train+blind)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2,choices=(1,2))
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if not args.verify_only:
        run(args.output.resolve(),args.workers)
    verify(args.output.resolve())
