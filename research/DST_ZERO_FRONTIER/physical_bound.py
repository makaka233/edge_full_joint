"""Request-matched lower bounds for any completing policy, with disjoint CPU collision certificates."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from research.DST_ARCHITECTURE_AUDIT.physical_floor import GA_MATRIX, IngressSimulator, decode_matrix
from research.DST_PLACEMENT_LEARNING.experiment import full_case
from scripts.prepare_joint_inputs import prepare


def paths(world, layout):
    """Unique best host at each stage, time to CPU, execution time and cost of bypass."""
    hosts = world.c.n
    cpu = world.stages[:, 0, None] / world.nodes[None, :, 0]
    step = world.stages[:, 1, None, None] * world.path_seconds_per_mbit + cpu[:, None, :]
    step = np.where(layout[:, None, :], step, np.inf)
    data = {}
    for service, chain in enumerate(world.c.services):
        after = {}
        suffix = np.zeros(hosts)
        for k in reversed(chain):
            after[k] = suffix
            suffix = (step[k] + suffix).min(1)
        prefix = None
        for k in chain:
            prefix = step[k] if prefix is None else (prefix[:, :, None] + step[k][None, :, :]).min(1)
            via = prefix + after[k]
            chosen = via.argmin(1)
            best = via[np.arange(hosts), chosen]
            np.testing.assert_allclose(best, suffix, rtol=0, atol=1e-10)
            regret = np.partition(via, 1, axis=1)[:, 1] - best
            for a, host in enumerate(chosen):
                if regret[a] > 1e-9:
                    data.setdefault((service, a), []).append((int(host), float(prefix[a, host]-cpu[k,host]),
                        float(cpu[k,host]), float(regret[a])))
    return data


def pair_penalties(by_host, request_count):
    """Each retained edge gives a sum bound. Reuse neither member in another retained edge."""
    edges = {}
    for jobs in by_host.values():
        live = []
        for start, end, bypass, identifying in sorted(jobs):
            live = [job for job in live if job[1] > start]
            for prev_start, prev_end, prev_bypass, other in live:
                if identifying == other:
                    continue
                # The earliest feasible CPU intervals overlap. At least this
                # much time must shift, unless either request changes host.
                # Containment requires summing work versus the whole envelope.
                excess = (end-start) + (prev_end-prev_start) - (max(end,prev_end)-min(start,prev_start))
                lb = min(excess, bypass, prev_bypass) - 1e-8
                if lb > 0:
                    edge = (min(identifying, other), max(identifying, other))
                    edges[edge] = max(lb, edges.get(edge, 0.))
            live.append((start,end,bypass,identifying))
    used = np.zeros(request_count, dtype=bool)
    pairs = []
    for (i,j), value in sorted(edges.items(), key=lambda x: -x[1]):
        if not (used[i] or used[j]):
            used[[i,j]] = True
            pairs.append((i,j,value))
    return pairs


def measure(case_name, reference, output, static_design=None, groups=False):
    prepare()
    root = output.parent
    root.mkdir(parents=True, exist_ok=True)
    native.ROOT = root / ('inputs_' + case_name)
    native.install('multi')
    case = full_case(case_name)
    env = native._world(case, native.read('runs/results/EXP112/protocol.json')['candidate'])
    world = env.w
    shape = (env.K,env.N)
    sim = IngressSimulator(world, decode_matrix(GA_MATRIX, shape), scheduler=None, collect=False)
    external = []
    period = []
    for p in range(168):
        arrivals = world.arrivals(24.*p,24.*(p+1),None)
        sim.add_arrivals(arrivals)
        sim.run_until(24.*(p+1))
        period.extend([p]*len(arrivals))
        external.append(native.c.r.fp([[int(a.user),int(a.access),int(a.service),round(a.time-24.*p,9)] for a in arrivals]))
        if p<167:
            world.advance()
            world.t=24.*(p+1)
    sim.run_until(168*24.+env.tail)
    if sim.active_requests:
        raise AssertionError('Incomplete radio simulation')
    signature = sha256()
    key = struct.Struct('<QQIIdI')
    by_host = defaultdict(list)
    eligible = np.ones(shape,dtype=bool)
    design = None
    if static_design is not None:
        recorded = json.loads(static_design.read_bytes())
        if recorded['case'] != case:
            raise ValueError('Static deployment was generated for a different demand')
        design = recorded['matrices']['cap13.5']
        eligible = decode_matrix(design['hex'], shape)
        with (reference/'periods.jsonl').open(encoding='utf-8') as stream:
            actual = [json.loads(line)['active_matrix'] for line in stream]
        if len(actual)!=168 or any(mask!=design['hex'] for mask in actual):
            raise ValueError('Conditional bound requires that exact static received layout')
    assignments = paths(world,eligible)
    all_nodes = solo_delay_bounds(world,eligible)
    solo, wireless = [], []
    for i,(request,p) in enumerate(zip(sim.requests,period,strict=True)):
        ar = request.arrival
        signature.update(key.pack(request.id,ar.user,ar.access,ar.service,ar.time,p+1))
        upload = request.first_ready-ar.time
        radio_solo = world.stages[world.c.services[ar.service][0],1] / world.nodes[ar.access,3]
        wireless.append(upload)
        solo.append(upload-radio_solo+all_nodes[ar.access,ar.service])
        for host,offset,work,bypass in assignments.get((ar.service,ar.access), ()):
            start = request.first_ready+offset
            by_host[host].append((start,start+work,bypass,i))
    flows = json.loads((reference/'flows.json').read_bytes())
    if external != flows['external_step_hashes'] or signature.hexdigest()!=flows['request_identity_sha256']:
        raise AssertionError('Radio requests do not match independent physical reference')
    pairs = pair_penalties(by_host,len(solo))
    solo=np.asarray(solo)
    period=np.asarray(period)
    counts=np.bincount(period,minlength=168)
    if np.any(counts==0):
        raise ValueError('Expected traffic in each test window')
    penalty=sum(v for _,_,v in pairs)
    count_scaled=sum(v/max(counts[period[i]],counts[period[j]]) for i,j,v in pairs)/168.
    fee_unit = (env.spec[:,None,:]/env.capacity[None,:,:]).sum(2).min(1).sum()/env.N*env.cost['resource_normalizer']
    fee_lower=(env.cost['holding_weight'] + env.cost['switch_weight']/168.)*fee_unit
    if design is not None:
        fee_lower = design['fee']/168.
    mean_period=(np.bincount(period,weights=solo)/counts).mean()
    result=dict(case=case_name,scope='fixed_cap13.5' if design else 'all_legal_deployments',requests=len(solo),request_identity_sha256=signature.hexdigest(),
                external_sha256=sha256('\n'.join(external).encode()).hexdigest(),periods=168,
                wireless_mean_ms=float(np.mean(wireless)*1000),all_nodes_solo_mean_ms=float(1000*solo.mean()),
                solo_p99_ms=float(1000*np.quantile(solo,.99)),disjoint_pairs=len(pairs),
                collision_correction_ms=float(1000*penalty/len(solo)),
                certified_mean_ms=float(1000*(solo.sum()+penalty)/len(solo)),
                per_window_fee_lower=float(fee_lower),
                reward_upper=float(-env.cost['delay_weight']*(mean_period+count_scaled)-fee_lower))
    arrays = dict(solo_seconds=solo,period=period,
                  pairs=np.asarray([(i,j) for i,j,_ in pairs],dtype=int).reshape(-1,2),
                  pair_penalty_seconds=np.asarray([v for _,_,v in pairs]))
    if groups:
        from research.DST_ZERO_FRONTIER.group_bound import tighten
        improved = tighten(by_host,pairs)
        members = np.full((len(improved),4), -1, dtype=int)
        penalties = []
        weighted = []
        for row,(group,value) in enumerate(improved.items()):
            members[row,:len(group)] = group
            penalties.append(value)
            weighted.append(value/max(counts[period[i]] for i in group))
        result['pair_only_mean_ms'] = result['certified_mean_ms']
        result['group_size_counts'] = {size:sum(len(key)==size for key in improved) for size in (2,3,4)}
        result['group_correction_ms'] = 1000*sum(penalties)/len(solo)
        result['certified_mean_ms'] = 1000*(solo.sum()+sum(penalties))/len(solo)
        result['reward_upper'] = float(-env.cost['delay_weight']*(mean_period+sum(weighted)/168.)-fee_lower)
        arrays.update(group_members=members,group_penalty_seconds=np.array(penalties))
    baseline=json.loads((reference/'metrics.json').read_bytes())
    if not (baseline['requests']==len(solo) and baseline['task_penalized']*1000>=result['certified_mean_ms']-1e-5
            and baseline['reward']<=result['reward_upper']+1e-7):
        raise AssertionError('Independent completed trajectory violates bound')
    np.savez_compressed(output.with_suffix('.npz'),**arrays)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',required=True,choices=('A','B','C','H1','H2'))
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--static-design',type=Path,help='Optional cap13.5 layout, with its own matching static evaluation reference')
    p.add_argument('--groups',action='store_true',help='Also certify unavoidable contention for groups of up to four requests')
    a=p.parse_args()
    measure(a.case,a.reference.resolve(strict=True),a.output.resolve(),a.static_design,a.groups)
