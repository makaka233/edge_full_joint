"""Independent P9 and native runs on bounded diagnostic tapes straddling 7200s."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from tests.fixtures.p9_engine import ROOT as P9_ENGINE
from edge_d._engine.edge_rl.config import Config
from edge_d._engine.edge_rl.model import World, Arrival
from edge_d.world import CONFIG_DIR, LoadAwareHeuristic
from edge_s.agent import SchedulingAgent
from edge_joint.physical_rebuild import checkpoint
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator, timed_request_metrics
from simulation.native.paths import CONTRACT, NATIVE
from simulation.reward import RAM_NODE, SSD_NODE, RAM_STAGE, SSD_STAGE, legal, holding_cost, switch_cost
from simulation.topology import P, WORK, OUT, STAGE_SERVICE
from simulation.demand import FormalDemand, make_plan
from simulation.environment import Runner
from training.trainer import settled_record
from .p9_original_trace_hook import trace_original_p9
from .compare_p9_tapes import compare, sha, SOURCE_P9_COMMIT
from .acceptance_source_integrity import verify
from .release_gate import REQUIRED_PHYSICAL_CASES

LIMIT = 1000000


def dump(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def write(file, data):
    file.write_text(dump(data) + '\n', encoding='utf8')


def table(key):
    head = (NATIVE / 'scenario.hpp').read_text()
    return json.loads('[' + re.search(key + r'\[\d+\] = \{([^}]+)', head)[1] + ']')


def environment(demand):
    # World constructs all routes independently from the frozen undirected graph.
    c = Config.load(CONFIG_DIR / 'world.json')
    c.nodes = [[v, RAM_NODE[i], SSD_NODE[i], 300., i//8] for i, v in enumerate(P['cpu'])]
    c.stages = [[v, P['input'][i], OUT[i], RAM_STAGE[i], SSD_STAGE[i]] for i, v in enumerate(WORK)]
    c.services = P['services']
    bw = table('BANDWIDTH')
    assert bw[::2] == bw[1::2]
    c.links = [[a,b,bw[2*i],w] for i,(a,b,w) in enumerate(P['edges'])]
    c.s_competition_context = c.s_next_context = True
    c.cpu_allocator = 'kkt'
    world = World(c)
    world.t = 0.
    world.node_demand = lambda: demand[0]
    paths, caps = Runner.physical_routes()
    np.testing.assert_allclose(paths, world.path_seconds_per_mbit, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(caps, bw)
    cost = json.loads((CONFIG_DIR / 'experiment.json').read_text())['cost_model']
    return SimpleNamespace(c=c, w=world, spec=world.stages[:,3:5], capacity=world.nodes[:,1:3], N=32, cost=cost)


def inputs(case, seed):
    idx = REQUIRED_PHYSICAL_CASES.index(case)
    plan = make_plan(seed)
    rate = .25 if case == 'normal_low' else 1.
    dem = FormalDemand(plan, seed, rate_scale=rate)
    rng = np.random.default_rng(seed + 9202 + 1000*idx)
    rows, demands = [], []
    for start, end in [(7180.,7200.),(7200.,7220.)]:
        demands.append(dem.node_demand(start,end))
        rows.append([dict(arrival=a.time, user=int(a.user), access=a.access, service=a.service)
                     for a in dem.arrivals(start,end,rng)])
        dem.advance()
    if case == 'deadline_boundary':
        # Explicit diagnostic collision: genuine generated marks, tied deadlines
        # and later arrivals at exactly t+1.5, plus a deadline at the GS boundary.
        for i in range(60):
            rows[0][-60+i]['arrival'] = 7198.5 if i < 30 else 7198.75
        for i in range(4):
            rows[1][i]['arrival'] = 7200.25
        for batch in rows:
            batch.sort(key=lambda r:r['arrival'])
    for i, row in enumerate(rows[0]+rows[1]):
        row['id'] = i
    layouts = []
    for key in ('A_HOSTS','B_HOSTS'):
        layout = np.zeros((28,32),bool)
        layout[:,table(key)] = True
        layouts.append(layout)
    if case in ('legal_bad_overload','deadline_boundary'):
        layouts[0][:] = False
        layouts[0][:,0] = True
    if case not in ('keep_redeploy','full_state_resume'):
        layouts[1] = layouts[0].copy()
    assert all(legal(x) for x in layouts)
    return rows, demands, layouts


def source_state(sim):
    sim.verify()
    cpu = np.zeros((28,32))
    flight = np.zeros_like(cpu)
    for r in sim.requests:
        if r.lifecycle_status != 'ACTIVE':
            continue
        kind, node, jid = r.current_handle
        k = sim.c.services[r.arrival.service][r.index]
        if kind == 'cpu':
            cpu[k,node] += sim.cpu[node].jobs[jid].remaining
        if kind == 'wired':
            flight[k,r.destination] += sim.c.stages[k][0]
    return dict(active=sim.active_requests, cpu=cpu.tolist(), inbound=flight.tolist(),
                wired=[r.outstanding() for r in sim.wired], clock=sim.now)


def native_state(engine):
    assert engine.verify()['code'] == 0
    cpu, flight, wired = engine.physical_snapshot()
    return dict(active=engine.active(), cpu=cpu.tolist(), inbound=flight.tolist(),
                wired=wired.tolist(), clock=engine.time)


def account(period, layout, old, metrics, cost, switch):
    return dict(kind='arrival_account', period=period, arrived=metrics['requests'],
                completed=metrics['completed'], timed_out=metrics['timed_out'],
                mean_penalized_s=metrics['e2e_penalized'], holding=cost, switching=switch,
                reward_raw=-(10*metrics['e2e_penalized'] + cost + switch))


def run_source(folder, manifest, rows, demands, layouts, policy, resume):
    current = [demands[0]]
    env = environment(current)
    sim = CancellablePeriodSimulator(env, layouts[0], policy, 1, 0, False,
                                     request_timeout_seconds=1.5, observe_placement=True)
    parts, states, fees = [], [], []
    for p in range(2):
        file = folder / f'python{p}.jsonl'
        with trace_original_p9(sim, file, manifest, limit=LIMIT):
            current[0] = demands[p]
            change = sim.redeploy(layouts[p])
            sim.refresh_pressure()
            fees.append((sim.holding_cost(),change['switch_cost']))
            sim.add_arrivals([Arrival(q['arrival'], q['user'], q['access'], q['service']) for q in rows[p]])
            sim.run_until([7200.,7222.][p])
            states.append(source_state(sim))
        parts.append(file)
        if p == 0 and resume:
            cp = folder / 'live_python.json'
            fp = manifest['traffic_sha256']
            checkpoint.save_checkpoint(checkpoint.snapshot(sim,external_fingerprint=fp), cp)
            sim = checkpoint.restore(checkpoint.load_checkpoint(cp), env, policy, external_fingerprint=fp)
            assert source_state(sim) == states[0]
    assert not sim.active_requests
    accounts = []
    for p in range(2):
        metrics = timed_request_metrics([r for r in sim.requests if int(r.arrival.time//7200)==p])
        accounts.append(account(p,layouts[p],layouts[max(0,p-1)],metrics,*fees[p]))
    return parts, states, accounts


def run_native(folder, rows, demands, layouts, net, resume):
    engine = Runner()
    parts, states, accounts = [], [], []
    engine.set_layout(layouts[0])
    if net is not None:
        engine.set_native_s24(net, epsilon=0., seed=724, resource_q_prior=True)
    try:
        for p in range(2):
            if not p or resume:
                file = folder / f'native{p}.jsonl'
                engine.enable_event_trace(file,folder/'manifest.json',limit=LIMIT)
                parts.append(file)
            if p and not np.array_equal(layouts[0],layouts[1]):
                engine.set_layout(layouts[p])
            engine.set_stage_work_rates(demands[p].sum(0)[STAGE_SERVICE]*WORK)
            engine.arrivals(rows[p])
            engine.advance([7200.,7222.][p])
            engine.flush_event_trace()
            states.append(native_state(engine))
            if not p:
                split = sum(1 for _ in file.open())-1
                if resume:
                    cp = folder / 'live_native.bin'
                    engine.save_physical(cp)
                    engine.close()
                    engine = Runner()
                    engine.restore_physical(cp)
                    assert native_state(engine) == states[0]
        assert engine.active() == 0
        for p in range(2):
            m = engine.macro(p)
            assert m['pending'] == 0
            layout, old = layouts[p], layouts[max(0,p-1)]
            record = settled_record(p,dict(layout=layout,old=old,action='KEEP' if np.array_equal(old,layout) else 'REDEPLOY'),m)
            accounts.append(dict(kind='arrival_account',period=p,arrived=m['arrived'],completed=m['completed'],
                                 timed_out=m['timed_out'],mean_penalized_s=m['mean_penalized_s'],
                                 holding=holding_cost(layout),switching=switch_cost(old,layout),reward_raw=record['reward_raw']))
        return parts, states, accounts, split
    finally:
        engine.close()


def assemble(folder, side, manifest, parts, states, accounts, split=None):
    # Join adjacent recorders on the SAME live run. Never reorder, drop, or
    # copy events between engines. Raw segment hashes and local ordinals retained.
    chunks, hashes = [], {}
    for file in parts:
        data = [json.loads(line) for line in file.read_text().splitlines()]
        assert data[0] == manifest and len(data)-1 < LIMIT
        assert all(q['sequence']==i for i,q in enumerate(data[1:]))
        chunks.append(data[1:])
        hashes[file.name] = sha(file)
    if len(chunks)==1:
        chunks = [chunks[0][:split],chunks[0][split:]]
    target = folder / (side+'.jsonl')
    n = 0
    with target.open('x',encoding='utf8') as out:
        out.write(dump(manifest)+'\n')
        for p, chunk in enumerate(chunks):
            for row in chunk + [dict(kind='boundary', **states[p])]:
                row['sequence'] = n
                if row['kind']=='arrival':
                    row['deadline_s'] = row['time_s']+1.5
                out.write(dump(row)+'\n')
                n += 1
        for row in accounts:
            out.write(dump(dict(row,sequence=n))+'\n')
            n += 1
    if side=='python':
        meta = [json.loads(Path(str(f)+'.provenance.json').read_text()) for f in parts]
        for m, f in zip(meta,parts):
            assert m['source_trace_sha256']==sha(f)
        write(Path(str(target)+'.provenance.json'), dict(meta[0], source_trace_sha256=sha(target),
              comparison_records=n, raw_segments=hashes, segment_provenance=meta))
    write(folder/(side+'_segments.json'),hashes)
    return target


def pair(directory, case, seed, weights):
    folder = directory/case
    folder.mkdir(parents=True,exist_ok=False)
    rows, demands, layouts = inputs(case,seed)
    write(folder/'traffic.json',rows)
    write(folder/'layout.json',[x.astype(int).tolist() for x in layouts])
    write(folder/'physics.json',dict(inputs=P,bw=table('BANDWIDTH'),ap=300,allocator='kkt',
          demand=[d.tolist() for d in demands],deadline=1.5,penalty=10,
          contract=sha(CONTRACT)))
    net = None
    if case=='learned_S':
        if not weights:
            raise ValueError('Supply a trusted, actually trained S evaluation package')
        payload = torch.load(weights,map_location='cpu',weights_only=False)
        assert any(not torch.equal(payload['early_S'][k],v) for k,v in payload['late_S'].items())
        agent = SchedulingAgent(seed=seed,resource_q_prior=True)
        agent.online.load_state_dict(payload['late_S'])
        net = agent.online.eval()
        policy = agent.scheduler(np.random.default_rng(seed),0.)
        spec = dict(model=sha(weights),strategy='late_S resource Q',epsilon=0.,prior=True)
    else:
        policy = LoadAwareHeuristic().scheduler()
        spec = dict(model=sha(P9_ENGINE/'edge_d/world.py'),strategy='LoadAwareHeuristic')
    write(folder/'policy.json',spec)
    manifest = dict(kind='manifest',source_commit=SOURCE_P9_COMMIT,case=case,seed=seed,
                    **{k+'_sha256':sha(folder/(k+'.json')) for k in ('physics','policy','traffic','layout')})
    write(folder/'manifest.json',manifest)
    resume = case=='full_state_resume'
    a = run_source(folder,manifest,rows,demands,layouts,policy,resume)
    src = assemble(folder,'python',manifest,*a)
    b = run_native(folder,rows,demands,layouts,net,resume)
    dst = assemble(folder,'native',manifest,*b)
    result = compare(src,dst,minimum_records=1000)
    counts = result['counts']
    assert counts['arrival']==sum(map(len,rows))
    assert a[1][0]['active']>0, 'No live boundary request'
    assert counts['kkt'] and counts['stage_finish'] and counts['dispatch']
    if case in ('legal_bad_overload','deadline_boundary'):
        assert counts['timeout']>0
    if case in ('keep_redeploy','full_state_resume'):
        assert counts['layout']==1
    if case=='deadline_boundary':
        events=[json.loads(line) for line in src.read_text().splitlines()]
        tied=[q['kind'] for q in events if q.get('time_s')==7200.25 and q['kind'] in ('timeout','arrival')]
        assert 'arrival' in tied and 'timeout' in tied and tied==sorted(tied,reverse=True)
    result.update(case=case,source_trace_path=src.relative_to(directory).as_posix(),
                  candidate_trace_path=dst.relative_to(directory).as_posix(), accounts=a[2],
                  active_at_7200=a[1][0]['active'],restored_both=resume)
    receipt = directory/(case+'.json')
    write(receipt,result)
    verify(case,receipt)
    print(case,counts,'active at 7200',result['active_at_7200'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--cases',nargs='+',choices=REQUIRED_PHYSICAL_CASES,default=REQUIRED_PHYSICAL_CASES)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    torch.set_num_threads(1)
    failed=[]
    for case in args.cases:
        seed = 13 if case in ('normal_high','keep_redeploy','learned_S','deadline_boundary') else 14
        try:
            pair(args.output,case,seed,args.weights)
        except Exception:
            traceback.print_exc()
            failed.append(case)
    if failed:
        raise SystemExit('Failed: '+str(failed))


if __name__=='__main__':
    main()
