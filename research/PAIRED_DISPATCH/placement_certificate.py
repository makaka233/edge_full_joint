"""Certify compulsory CPU overload and replay a feasible alternative under the same price ceiling."""
import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_d.physical import hasharr
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok, footprint, switch_cost
from edge_joint.adaptive_training import matrix_hex, request_metrics
from edge_joint.joint_report import physical_evaluation
from research.DST_ARCHITECTURE_AUDIT.physical_floor import decode_matrix
from research.DST_ZERO_FRONTIER.attainable import make_layouts
from research.DST_ZERO_FRONTIER.forced_capacity import minimum_unfinished
from research.DST_ZERO_FRONTIER.solo_layout import cheapest
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare
from .deployment_bottleneck import checksum
from .opportunity import csv_rows, write_json

SEEDS = {923:20390511,924:20390512}
HORIZON = 168


def price(env, matrix):
    if not matrix.any(axis=1).all() or not capacity_ok(matrix, env.spec, env.capacity):
        raise ValueError('Physical deployment is infeasible')
    return HORIZON*env.cost['holding_weight']*footprint(env,matrix)+switch_cost(env,np.zeros_like(matrix),matrix)


def load_matched_arrivals(env, original_rows):
    service_counts = np.zeros(len(env.c.services), dtype=np.int64)
    out = []
    for i, ref in enumerate(original_rows):
        begin = i*24
        arrivals = env.w.arrivals(begin,begin+24,None)
        requests = np.bincount([a.service for a in arrivals],minlength=len(service_counts))
        external = native.c.r.fp([[a.user,a.access,a.service,round(a.time-begin,9)] for a in arrivals])
        hashes = (hasharr(arrivals),external)
        if (int(ref['period']) != i+1 or int(ref['requests']) != len(arrivals) or
                hashes != (ref['trace_sha256'],ref['external_sha256'])):
            raise ValueError(f'Reconstructed arrivals differ in physical period {i+1}')
        out.append(dict(period=i+1,requests=len(arrivals),trace_sha256=hashes[0],external_sha256=hashes[1],
                        **{f'service_{k}':int(n) for k,n in enumerate(requests)}))
        service_counts += requests
        if i+1 < HORIZON:
            env.w.advance()
            env.w.t = begin+24.
    return service_counts,out


def compulsory_certificate(env, layout, counts):
    singleton = layout & (layout.sum(axis=1,keepdims=True)==1)
    seconds = np.stack([(env.w.stages[chain,0,None]*singleton[chain]).sum(axis=0)/env.w.nodes[:,0]
                        for chain in env.c.services])
    required = counts @ seconds
    time = 24*HORIZON+env.tail
    hosts = []
    for j in np.flatnonzero(singleton.any(axis=0)):
        overload = float(required[j])-time
        missed = minimum_unfinished(counts, seconds[:,j], overload)
        hosts.append(dict(host=int(j),exclusive_stages=np.flatnonzero(singleton[:,j]).tolist(),
                          per_service_compulsory_cpu_seconds=seconds[:,j].tolist(),
                          required_cpu_seconds=float(required[j]),available_cpu_seconds=float(time),
                          minimum_cpu_overflow_seconds=max(0.,overload),min_unfinished=missed))
    return dict(terminal_time_seconds=time,counts_by_service=counts.tolist(),hosts=hosts,
                min_unfinished=max((h['min_unfinished'] for h in hosts),default=0))


def run(root, original, index):
    folder = root/str(index)
    folder.mkdir(parents=True,exist_ok=True)
    spec = native.read('runs/results/EXP112/protocol.json')['candidate']
    case = exp115_train.make_case(SEEDS[index],'test',index,h=HORIZON)
    reference = original/f'native_20261113_32_{index}'
    ref_json = json.loads((reference/'summary.json').read_text())
    if checksum(reference/'windows.csv')!=ref_json['windows_sha256']:
        raise ValueError('Original request-identity reference differs')
    with (reference/'windows.csv').open(newline='') as stream:
        original_rows=list(csv.DictReader(stream))
    if len(original_rows)!=HORIZON:
        raise ValueError('Need a full 168-window native reference')
    env = native.world(case,spec)
    env.w.t=0
    # Both layouts are finalized from infrastructure and opening observable inputs before arrivals are replayed.
    ideal = cheapest(env)
    layout = decode_matrix(ideal['matrix'],(env.K,env.N))
    ceiling = price(env,layout)
    if ideal['access_service_pairs']!=320 or abs(ceiling-ideal['price'])>1e-8:
        raise ValueError('Opening 320-pair price certificate failed')
    alternative,details = make_layouts(env,caps=(ceiling,),scenarios=12,temperature=.015)[f'cap{ceiling:g}']
    paid = price(env,alternative)
    if paid>ceiling+1e-8 or abs(paid-details['fee'])>1e-8:
        raise ValueError('Feasible alternative exceeds common ceiling')
    write_json(folder/'layouts.json',dict(case=index,certified=ideal,alternative=dict(**details,matrix=matrix_hex(alternative)),
                                          tariff_ceiling=ceiling))
    counts, identity_rows = load_matched_arrivals(env,original_rows)
    certificate = compulsory_certificate(env, layout, counts)
    write_json(folder/'capacity_certificate.json',certificate)
    csv_rows(folder/'arrivals.csv',identity_rows)
    print(index,'price',ceiling,'alternate',paid,'compulsory unfinished',certificate['min_unfinished'],flush=True)
    learner=native.Learners(20261113)
    with patch.object(learner.s,'observe_dispatch',None,create=True),policy_context(learner,DispatchWeights()):
        result=physical_evaluation(learner,case,spec,periods=HORIZON,policy='keep',
                                   placement_transform=lambda _env,_proposal,_period: alternative)
    m=result['metrics']
    if (not result['complete_episode'] or result['train'] or result['new_T_updates'] or result['trace_hash']!=ref_json['trace']
            or m['requests']!=int(counts.sum()) or len(result['rows'])!=HORIZON):
        raise ValueError('Alt physical stream, frozen policy or request set differs')
    rows = []
    for r,e,source in zip(result['rows'],result['external_step_hashes'],original_rows,strict=True):
        if (r['active_matrix']!=matrix_hex(alternative) or (r['trace_sha256'],e,r['requests'])!=
                (source['trace_sha256'],source['external_sha256'],int(source['requests']))):
            raise ValueError('Physical layout or per-period arrivals differ')
        rows.append(dict(period=r['period'],requests=r['requests'],reward=r['reward_raw'],
                         penalized_seconds=r['e2e_penalized'],holding=r['holding_cost'],switch=r['switch_cost'],
                         censored=r['censored'],dropped=r['drops'],backlog_out=r['backlog_out'],action=r['action'],
                         matrix=r['active_matrix'],trace_sha256=r['trace_sha256'],external_sha256=e))
    np.testing.assert_allclose([paid,m['total']],[sum(r['holding']+r['switch'] for r in rows)]*2,rtol=0,atol=1e-8)
    if [r['action'] for r in rows]!=['BOOTSTRAP']+['KEEP']*(HORIZON-1):
        raise ValueError('Physical policy did not execute a static alternative')
    csv_rows(folder/'windows.csv',rows)
    peak=max(certificate['hosts'],key=lambda h:h['min_unfinished'])
    out=dict(case=index,requests=m['requests'],certified_layout_fee=ceiling,certified_replicas=ideal['replicas'],
             isolated_origin_service_optima=ideal['access_service_pairs'],overloaded_node=peak['host'],
             required_cpu_seconds_at_bottleneck=peak['required_cpu_seconds'],terminal_seconds=certificate['terminal_time_seconds'],
             certified_min_unfinished=certificate['min_unfinished'],certified_min_unfinished_fraction=certificate['min_unfinished']/m['requests'],
             alternate_fee=paid,alternate_replicas=int(alternative.sum()),alternate_mean_ms=1000*m['task_penalized'],
             alternate_p99_ms=1000*m['p99'],alternate_reward=m['reward'],alternate_terminal=m['terminal'],
             alternate_censored=m['censored'],alternate_severe=m['severe'],alternate_dropped=m['dropped'],
             trace=ref_json['trace'],external=ref_json['external'],reference_windows_sha256=ref_json['windows_sha256'],
             alternate_windows_sha256=checksum(folder/'windows.csv'))
    write_json(folder/'summary.json',out)
    print(index,'alternate',m['reward'],m['terminal'],m['censored'],flush=True)


def score_upper_bound(folder, summary, identity_rows):
    """Relax who misses the deadline and give all remaining requests zero delay."""
    case=exp115_train.make_case(SEEDS[summary['case']],'test',summary['case'],h=HORIZON)
    env=native._world(case,native.read('runs/results/EXP112/protocol.json')['candidate'])
    env.w.t=0.
    weighted=[]
    for i,ident in enumerate(identity_rows):
        start=24*i
        arrivals=env.w.arrivals(start,start+24,None)
        if len(arrivals)!=int(ident['requests']) or hasharr(arrivals)!=ident['trace_sha256']:
            raise ValueError('Reward certificate must see the same arrivals')
        deadline=start+24+env.tail
        damages=np.array([deadline-a.time+env.failure_penalty for a in arrivals])
        if len(arrivals):
            # Score the hypothetical all-unfinished cohort with the real production rule.
            mock=[SimpleNamespace(id=j,arrival=a,finish=None) for j,a in enumerate(arrivals)]
            scored=request_metrics(mock,deadline,env.failure_penalty)
            assert (scored['censored']==len(arrivals) and scored['drops']==0 and
                    np.isclose(damages.mean(), scored['e2e_penalized']))
            weighted.append(damages/len(damages))
        else:
            weighted.append(np.empty(0))
        if i+1<HORIZON:
            env.w.advance()
            env.w.t=start+24.
    masses=np.concatenate(weighted)
    if len(masses)!=summary['requests'] or np.any(masses<=0):
        raise ValueError('Deadline-weighted request masses incomplete')
    k=summary['certified_min_unfinished']
    chosen=np.argsort(masses,kind='stable')[:k]
    periods=np.repeat(np.arange(HORIZON),[len(w) for w in weighted])
    chosen_n=np.bincount(periods[chosen],minlength=HORIZON)
    chosen_impact=np.bincount(periods[chosen],weights=masses[chosen],minlength=HORIZON)
    csv_rows(folder/'score_bound_witness.csv',
             [dict(period=i+1,requests=len(w),relaxed_missed_count=int(chosen_n[i]),
                   relaxed_penalized_delay_seconds=chosen_impact[i]) for i,w in enumerate(weighted)])
    assert chosen_n.sum()==k
    if k==0:
        floor=0.
    else:
        floor=float(np.partition(masses,k-1)[:k].sum()/HORIZON)
    assert np.isclose(floor,chosen_impact.sum()/HORIZON)
    upper=-env.cost['delay_weight']*floor-summary['certified_layout_fee']/HORIZON
    return dict(certified_layout_raw_reward_upper=upper,
                min_guaranteed_raw_reward_gain=summary['alternate_reward']-upper,
                certified_min_period_mean_delay_seconds=floor,
                delay_weight=env.cost['delay_weight'],failure_penalty_seconds=env.failure_penalty)


def verify(root):
    tables=[]
    checks={}
    for case in SEEDS:
        folder=root/str(case)
        get=lambda name:json.loads((folder/name).read_text())
        s=get('summary.json')
        c=get('capacity_certificate.json')
        designs=get('layouts.json')
        with (folder/'arrivals.csv').open(newline='') as f:
            requests=list(csv.DictReader(f))
        with (folder/'windows.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        count=np.array([sum(int(r[f'service_{k}']) for r in requests) for k in range(10)])
        np.testing.assert_array_equal(count,c['counts_by_service'])
        assert len(rows)==len(requests)==HORIZON and list(range(1,HORIZON+1))==[int(r['period']) for r in rows]
        assert len(c['hosts'])>0 and all(tuple(a[k] for k in ('period','requests','trace_sha256','external_sha256'))==
                                      tuple(b[k] for k in ('period','requests','trace_sha256','external_sha256'))
                                      for a,b in zip(requests,rows,strict=True))
        for h in c['hosts']:
            work=np.array(h['per_service_compulsory_cpu_seconds'])
            needed=float(count@work)
            assert np.isclose(needed,h['required_cpu_seconds'])
            assert minimum_unfinished(count,work,needed-4040)==h['min_unfinished']
        assert (s['certified_min_unfinished']==max(h['min_unfinished'] for h in c['hosts']) and
                s['alternate_fee']<=s['certified_layout_fee']+1e-8 and
                rows[0]['action']=='BOOTSTRAP' and all(r['action']=='KEEP' for r in rows[1:]) and
                {r['matrix'] for r in rows}=={designs['alternative']['matrix']} and
                checksum(folder/'windows.csv')==s['alternate_windows_sha256'])
        np.testing.assert_allclose(s['alternate_fee'],sum(float(r['holding'])+float(r['switch']) for r in rows))
        np.testing.assert_allclose(s['alternate_reward'],np.mean([float(r['reward']) for r in rows]))
        np.testing.assert_allclose(s['alternate_mean_ms'],1000*sum(int(r['requests'])*float(r['penalized_seconds']) for r in rows)/count.sum())
        assert s['alternate_censored']==sum(int(r['censored']) for r in rows)
        assert s['alternate_dropped']==sum(int(r['dropped']) for r in rows)
        assert s['alternate_severe']==sum(float(r['reward'])<=-20 for r in rows)
        s.update(score_upper_bound(folder,s,requests))
        write_json(folder/'summary.json',s)
        tables.append(s)
        checks[str(case)]={p.name:checksum(p) for p in sorted(folder.iterdir()) if p.is_file()}
    csv_rows(root/'summary.csv',tables)
    write_json(root/'verification.json',dict(cases=checks,matched_new_physical_windows=2*HORIZON,training_updates=0,
               certificate='Necessary work of singleton stages bounds the number that cannot finish by 4040 seconds at any S. '
                           'Per-node request lower bounds may overlap; the strongest single-node bound is reported. '
                           'The bad deployment is certified without a fabricated measured reward.',
               reward_upper='All arrivals are admitted and S selects only a legal host. A request unfinished at 4040s '
                            'misses its own native deadline. Sum the k smallest actual (deadline - arrival + penalty) '
                            '/ cohort size values, give all other requests zero latency, average over 168 windows, '
                            'and charge exact original fees. The witness allocation relaxes which requests miss.',
               alternative='Actual static placement, common ceiling on total 168-period holding plus opening installation tariff, '
                           'causal unit physical S, continuous queues and original eight-second tail.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--case',type=int,choices=tuple(SEEDS))
    a=p.parse_args()
    root=a.output.resolve()
    root.mkdir(exist_ok=True,parents=True)
    prepare()
    native.install('multi')
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=root) as temp, patch.object(exp115_parallel,'plan_guard',lambda _: nullcontext()):
        native.ROOT=Path(temp)/'plans'
        if a.case is None:
            verify(root)
        else:
            run(root,a.frozen.resolve(),a.case)


if __name__=='__main__':
    main()
