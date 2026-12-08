"""Run a complete pilot from the reproducible shared 64-GS prefix."""
import argparse
from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.paired_native import episode as ds_episode
from research.D_LEARNED.policy import install as install_placement
from research.DST_5040.deployment_improvement import ONLINE_PERIODS
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LEARNED.joint import enable_outcome
from scripts import exp088_run as timing
from scripts.exp112_training_safety import persistent_failure
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure

from .placement_timing import FactualDT
from .scheduler import install as install_scheduler

DEMAND_SEED = 20261113
ENDPOINTS = (0, 32, 64, 96, 176, 368, 704)


def save_policy(directory, learner, dt, gs):
    path = directory / 'snapshots' / f'{gs}.pt'
    publish(path, dict(kind='continuous_factual_policy', seed=learner.seed, checkpoint_gs=gs,
                       scales=learner.t.scales, d=learner.d.state_dict(), gate=learner.gate.state_dict(),
                       s=learner.s.state_dict(include_history=False),
                       online=dt.online.state_dict(), target=dt.target.state_dict()))


class FrozenTiming:
    def __init__(self, dt):
        self.dt = dt

    def act(self, observation, epsilon):
        if epsilon:
            raise ValueError('Frozen policy uses greedy timing')
        return (self.dt.act(observation, explore=False),)


class FrozenPolicy:
    def __init__(self, learner, dt):
        self.seed, self.cfg = learner.seed, learner.cfg
        self.d, self.gate, self.s = learner.d, learner.gate, learner.s
        self.t = FrozenTiming(dt)

    def state(self):
        return dict(d=self.d.state_dict(), s=self.s.state_dict(include_history=False),
                    gate=self.gate.state_dict(), t=self.t.dt.online.state_dict(),
                    target=self.t.dt.target.state_dict())


def restore_evaluation(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['kind'] == 'frozen_snapshot':
        from research.D_LEARNED.evaluate import restored
        return restored(path)[0]
    if state['kind'] != 'continuous_factual_policy':
        raise ValueError('Unrecognized frozen candidate checkpoint')
    learner = native.Learners(state['seed'], scales=state['scales'])
    install_placement(learner)
    learner.d.load_state_dict(state['d'])
    learner.gate.load_state_dict(state['gate'])
    enable_outcome(learner, cold_start=True, cold_sampling='resident-count')
    install_scheduler(learner).load_state_dict(state['s'])
    dt = FactualDT(learner, state['seed'])
    dt.online.load_state_dict(state['online'])
    dt.target.load_state_dict(state['target'])
    return FrozenPolicy(learner, dt)


def physical_row(gs, phase, case_id, r):
    return dict(training_gs=gs, phase=phase, case_id=case_id, period=r['period'],
                action=r.get('action'), raw_reward=float(r['reward_raw']),
                penalized_e2e_ms=1000*float(r['e2e_penalized']), requests=r['requests'],
                censored=r['censored'], dropped=r['drops'], backlog_out=r['backlog_out'],
                holding_cost=r['holding_cost'], switch_or_initial_cost=r['switch_cost'],
                trace_sha256=r.get('trace_sha256'))


def prefix_evidence(source, directory):
    rows = []
    for path in (source/'episodes').glob('*/*/training/*.json'):
        episode = json.loads(path.read_text())
        rows.extend(dict(**r, phase='DS', case_id=episode['meta']['case_id']) for r in episode['rows'])
    rows.sort(key=lambda r: r['training_gs'])
    if [r['training_gs'] for r in rows] != list(range(1, 65)):
        raise RuntimeError('Shared training prefix must include all 64 physical windows')
    append(directory/'windows.jsonl', rows)
    snapshots = directory/'snapshots'
    snapshots.mkdir()
    for gs in (0,32,64):
        for ext in ('.pt','.json'):
            name = str(gs) + ext
            try:
                os.link(source/'snapshots'/name, snapshots/name)
            except OSError:
                shutil.copyfile(source/'snapshots'/name, snapshots/name)


def cycle_train(learner, dt, spec, directory, exp, cycle, gs, budget):
    shadow = 32 if cycle == 0 else 0
    last_train = min(168, shadow + (budget-gs-shadow)//2)
    if last_train <= 0 or last_train % 8:
        raise ValueError('Use complete physical training blocks')
    case = make_case(DEMAND_SEED, 'T', cycle, h=168)
    env = native.world(case, spec)
    ctx, sim, previous = timing.context(), None, None
    dt.start_episode(horizon=168)
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    recent = deque(maxlen=16)
    def settle(entry, nxt):
        index, clock, r, requests = entry
        learner.s.settle(case['id'], r, requests, env)
        dt.settle(index, r['reward_raw'], nxt, terminal=index == 168)
        append(directory/'windows.jsonl', [physical_row(clock,'shadow_T' if index<=shadow else 'T',case['id'],r)])
        recent.append(r)
        return persistent_failure(recent)

    for p in range(1,169):
        active = p <= last_train
        prepared, proposal = dt.prepare(env, sim, ctx, p, case, model, explore=active)
        obs = None if p==1 else [*prepared['x'], (169-p)/167]
        forced = p == 1 or p <= shadow
        action = 1 if forced else dt.act(obs, explore=active)
        if active:
            gs += 1
            with learner.s.capture(case['id'], p):
                sim, row, cohort = timing.step(env,sim,ctx,p,case,model,prepared,action,finalize=p==168)
            dt.record(p, obs, action, proposal, sim.deployment, forced=forced, credit_d=p>shadow)
        else:
            sim, row, cohort = timing.step(env,sim,ctx,p,case,model,prepared,action,finalize=p==168)
        failure = None
        if previous is not None:
            timing.settle(env, previous[2], previous[3])
            if previous[0] <= last_train:
                failure = settle(previous, obs)
        previous = (p, gs, row, cohort)
        if p == 168 and active:
            failure = settle(previous, None) or failure
        if failure:
            native.write(directory/'stop.json',dict(reason=failure,cycle=cycle,period=p,gs=gs))
            return gs, True
        if not active or p % 8:
            continue
        update = dt.update()
        if p > shadow:
            ds_case = make_case(DEMAND_SEED, 'DS', learner.episodes, h=8)
            result = ds_episode(learner, ds_case, spec)
            append(directory/'windows.jsonl',
                   [physical_row(gs+i,'DS',ds_case['id'],r) for i,r in enumerate(result['rows'],1)])
            gs += 8
            if p in ONLINE_PERIODS or (cycle==0 and p==40):
                exp.refit_direct(learner, spec, cycle, p)
        status = dict(gs=gs, cycle=cycle, period=p, s_td=learner.s.td_steps, s_aux=learner.s.aux_steps,
                      s_windows=learner.s.settled_windows, s_events=learner.s.fact_events,
                      d_native=learner.episodes, d_factual=dt.d_updates, d_layouts=dt.admitted_d,
                      total_d_windows=dt.credited_windows, t_td=dt.t_updates, t_facts=dt.admitted_t, **update)
        append(directory/'updates.jsonl', [status])
        if gs in ENDPOINTS or gs==budget:
            save_policy(directory,learner,dt,gs)
            print(learner.seed, gs, json.dumps(status), flush=True)
    if sim.now != 168*24 + env.tail:
        raise RuntimeError('Continuous simulator missed its true physical terminal')
    if last_train < 168:
        # Only the final pending training cohort was settled during the frozen suffix.
        learner.s.discard_open_stream(case['id'])
        native.write(directory/'budget_boundary.json',dict(training_period=last_train,
                     frozen_suffix=168-last_train, final_time=sim.now, final_training_terminal=False))
    return gs, False


def train(seed, root, prefix_root, budget):
    if budget<368 or (budget-368)%16:
        raise ValueError('Use 368 GS followed by complete blocks of 16 main GS')
    prepare()
    source = prefix_root.resolve()/str(seed)
    if not (source/'training64.pt').exists():
        subprocess.run([sys.executable, '-m', 'research.FACTUAL_DST.prefix', '--seed',str(seed),
                        '--root',str(prefix_root.resolve())],check=True)
    directory=root.resolve()/str(seed)
    with run_lock(directory):
        if (directory/'windows.jsonl').exists():
            raise FileExistsError('Use an empty candidate directory for a fresh run')
        configure(directory)
        saved = torch.load(source/'training64.pt', weights_only=False, map_location='cpu')
        learner = native.Learners(seed,scales=saved['scales'])
        learner.restore(saved['state'])
        if learner.steps != 64 or learner.seed != saved['seed']:
            raise ValueError('Invalid protected prefix')
        del saved
        prefix_evidence(source,directory)
        install_scheduler(learner)
        dt=FactualDT(learner, seed)
        spec=native.read('runs/results/EXP112/protocol.json')['candidate']
        exp=Experiment('direct-matrix',directory/'snapshots',directory,set())
        gs, cycle, stopped = 64, 0, False
        while gs < budget and not stopped:
            gs, stopped=cycle_train(learner,dt,spec,directory,exp,cycle,gs,budget)
            cycle+=1
        if not stopped:
            clocks=sorted(json.loads(line)['training_gs'] for line in (directory/'windows.jsonl').read_text().splitlines())
            if clocks!=list(range(1,budget+1)):
                raise RuntimeError('The settled raw log does not cover every registered training GS')
        native.write(directory/'finished.json',dict(gs=gs,seed=seed,stopped=stopped,cycles=cycle))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--prefix-root',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--windows',type=int,default=704)
    args=parser.parse_args()
    train(args.seed,args.root,args.prefix_root,args.windows)
