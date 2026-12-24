"""Replay placement opportunity counts from recorded plans, never policies.

No model, weights, native library, environment, simulation or candidate search.
The remaining-capacity multiset is invariant under physical placement, so the
per-stage opportunity counts can be reconstructed without physical quota IDs.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def unpack(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8)).reshape(22,32).astype(np.int64)


def catalog():
    scenario=(ROOT/'simulation/native/scenario.hpp').read_text()
    profile=(ROOT/'simulation/native/resource_profile.hpp').read_text()
    arrays=lambda name: [np.array([float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',body)])
                        for body in re.findall(r'\b'+name+r'\[[^;]+?=\s*\{([^}]+)\}',scenario)]
    need=np.stack((arrays('STAGE_RAM')[-1],arrays('STAGE_SSD')[-1]),1).astype(np.int64)
    starts,lengths=arrays('START')[0].astype(int),arrays('LEN')[0].astype(int)
    service=np.repeat(np.arange(8),lengths)
    block=profile.split('#if defined(REBUILD111)',1)[1].split('#else',1)[0]
    text=re.search(r'constexpr Group groups\[\]=\{(.*?)\};',block,re.S)[1]
    groups=[tuple(map(int,re.findall(r'\d+',part))) for part in re.findall(r'\{([^}]+)\}',text)]
    caps=np.array([(ram,ssd) for n,ram,ssd in groups for _ in range(n)],np.int64)
    caps=caps[np.argsort(caps[:,0]*10000+caps[:,1])]
    routes=re.search(r'ROUTE\[32\]\[32\]\[6\]\s*=\s*(\{.*?\});',scenario,re.S)[1]
    routes=np.array(ast.literal_eval(routes.replace('{','[').replace('}',']')))
    assert need.shape==(22,2) and caps.shape==(32,2) and routes.shape==(32,32,6)
    assert np.array_equal(caps.sum(0),[864,13504])
    return need,caps,service,starts,lengths,routes


def opportunities(policy,need,caps):
    plan=unpack(policy['plan'])
    key=policy['key']; qkey=[*key[:-1],key[-1]//2,0]
    order=np.random.default_rng([*qkey,2]).permutation(22)
    remaining=caps.copy()
    free=np.zeros(22,int); entropy=np.zeros(22); ranks=np.zeros(22,int)
    class_counts=np.zeros(22,int); max_choice=np.zeros(22,int); forced=np.zeros(22,int)
    for rank,stage in enumerate(order):
        ranks[stage]=rank+1
        classes=np.unique(remaining,axis=0)
        class_counts[stage]=len(classes)
        for quota in classes:
            ids=np.flatnonzero((remaining==quota).all(1))
            m=len(ids); k=int(plan[stage,ids].sum())
            if k:
                assert (quota>=need[stage]).all()
            if 0<k<m:
                free[stage]+=k
                entropy[stage]+=math.log2(math.comb(m,k))
                max_choice[stage]=max(max_choice[stage],m)
            else:
                forced[stage]+=k
        remaining-=plan[stage,:,None]*need[stage]
        assert (remaining>=0).all()
    assert int(free.sum())==policy['free_placements']
    assert np.array_equal(plan.sum(1),policy['counts'])
    assert np.array_equal(free+forced,plan.sum(1))
    return dict(free=free.tolist(),forced=forced.tolist(),entropy_bits=entropy.tolist(),
                ranks=ranks.tolist(),classes=class_counts.tolist(),max_choice=max_choice.tolist(),
                order=order.tolist(),remaining=remaining.tolist())


def stage_summary(rows):
    if not rows:return {'n':0}
    return dict(n=len(rows),mean_replicas=float(np.mean([x['count'] for x in rows])),
                mean_free_replicas=float(np.mean([x['free'] for x in rows])),
                fraction_replicas_free=sum(x['free'] for x in rows)/sum(x['count'] for x in rows),
                deterministic_rows=sum(x['free']==0 for x in rows),
                deterministic_fraction=float(np.mean([x['free']==0 for x in rows])),
                singleton_rows=sum(x['count']==1 for x in rows),
                deterministic_singletons=sum(x['count']==1 and x['free']==0 for x in rows),
                mean_log2_available_subsets=float(np.mean([x['entropy'] for x in rows])),
                mean_order_rank=float(np.mean([x['rank'] for x in rows])))


def decision_summary(rows):
    if not rows:return {'n':0}
    return dict(n=len(rows),risk=sum(r['risk'] for r in rows),severe=sum(r['severe'] for r in rows),
                weighted_observed_s=sum(r['area'] for r in rows)/sum(r['arrivals'] for r in rows),
                mean_K=float(np.mean([sum(r['counts']) for r in rows])),
                mean_singletons=float(np.mean([r['counts'].count(1) for r in rows])),
                free_placements=float(np.mean([sum(r['opportunities']['free']) for r in rows])),
                cpu_busy_atleast_99pct=sum(r['cpu_fraction']>=.99 for r in rows),
                link_busy_atleast_99pct=sum(r['link_fraction']>=.99 for r in rows),
                any_singleton_colocated_pair=sum(r['singleton_colocated_pairs']>0 for r in rows),
                singleton_on_busiest_cpu=sum(r['singletons_on_busiest_cpu']>0 for r in rows),
                mandatory_busiest_link_any_service=sum(bool(r['mandatory_link_services']) for r in rows),
                mandatory_busiest_link_multiple_services=sum(len(r['mandatory_link_services'])>=2 for r in rows),
                mean_global_ram_fraction=float(np.mean([r['global_ram_fraction'] for r in rows])),
                mean_global_ssd_fraction=float(np.mean([r['global_ssd_fraction'] for r in rows])),
                mean_dominant_service_fraction=float(np.mean([r['dominant_service_fraction'] for r in rows if r['dominant_service'] is not None]))
                if any(r['dominant_service'] is not None for r in rows) else None)


def analyze(folder):
    need,caps,service,starts,lengths,routes=catalog()
    status=json.loads((folder/'status.json').read_bytes())
    assert status['version']['engine']=='df31ab2ccf30741a4758a125cf51e96f34af745c1654aa848efd7647b154aa72'
    files=sorted(folder.glob('*-train-*.json'))
    inputs={}; decisions=[]; stage_rows=[]; pairs=[]; gradients=[]
    for path in files:
        data=path.read_bytes(); inputs[path.name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        doc=json.loads(data); seed=int(path.name.split('-')[0]); update=int(path.stem.rsplit('-',1)[1])
        gradients.append(dict(model_seed=seed,update=update,quantity=doc['metrics']['quantity_gradient'],placement=doc['metrics']['placement_gradient']))
        first={}
        for row in doc['rows']:
            prev_t=prev_a=prev_n=0
            for step in row['steps']:
                if not step.get('policy_called',False):continue
                policy=step['policy']; matrix=unpack(policy['emitted'])
                assert policy['emitted']==step['packed']
                assert np.array_equal(matrix.sum(1),step['copies'])
                op=opportunities(policy,need,caps)
                report=step['report']; t=report['time']-prev_t
                area=step['risk']['area']-prev_a; arrivals=report['arrived']-prev_n
                assert t>0 and arrivals>0
                risk=bool(step['risk']['reason']); severe=risk or area>=10*arrivals
                single=np.flatnonzero(matrix.sum(1)==1)
                snode=matrix[single].argmax(1) if len(single) else np.empty(0,int)
                colocated=sum(int(v)*(int(v)-1)//2 for v in Counter(snode.tolist()).values())
                cpu=step['cpu']['busiest']; link=step['links']['busiest']
                mandatory=[]
                for s,(start,length) in enumerate(zip(starts,lengths,strict=True)):
                    for stage in range(start+1,start+length):
                        sources=np.flatnonzero(matrix[stage-1]); targets=np.flatnonzero(matrix[stage])
                        if all(link in routes[i,j] for i in sources for j in targets):
                            mandatory.append(s);break
                sa=step.get('service_area')
                dominant=None if sa is None else int(np.argmax(sa))
                if sa is not None:assert np.isclose(sum(sa),area,rtol=1e-7,atol=.001)
                d=dict(file=path.name,model_seed=seed,update=update,scenario=row['seed'],draw=row['draw'],
                       period=step['period'],key=policy['key'],counts=step['copies'],opportunities=op,
                       risk=risk,severe=severe,area=area,arrivals=arrivals,observed_s=area/arrivals,
                       seconds=t,packed=step['packed'],stamp=step['stamp'],plan=policy['plan'],
                       cpu_busiest=cpu,link_busiest=link,cpu_fraction=step['cpu']['busy']/t,
                       link_fraction=step['links']['busy']/t,
                       max_cpu_shared_fraction=step['cpu']['shared']/t,max_link_shared_fraction=step['links']['shared']/t,
                       singleton_colocated_pairs=colocated,singleton_nodes=snode.tolist(),
                       singletons_on_busiest_cpu=int((snode==cpu).sum()),
                       stages_on_busiest_cpu=np.flatnonzero(matrix[:,cpu]).tolist(),
                       mandatory_link_services=mandatory,dominant_service=dominant,
                       dominant_service_fraction=None if sa is None else max(sa)/sum(sa),
                       service_area=sa,global_ram_fraction=float((matrix.sum(1)*need[:,0]).sum()/864),
                       global_ssd_fraction=float((matrix.sum(1)*need[:,1]).sum()/13504))
                decisions.append(d)
                if step['period']==0:first[(row['seed'],row['draw'])]=d
                for i in range(22):
                    stage_rows.append(dict(model_seed=seed,update=update,period=step['period'],stage=i,
                        severe=severe,risk=risk,resource='light_2_4' if np.array_equal(need[i],[2,4]) else 'heavy',
                        dominant_service_stage=dominant is not None and service[i]==dominant,
                        count=int(matrix[i].sum()),free=op['free'][i],forced=op['forced'][i],entropy=op['entropy_bits'][i],
                        rank=op['ranks'][i],singleton_on_busiest_cpu=matrix[i].sum()==1 and matrix[i,cpu]==1))
                prev_t,prev_a,prev_n=report['time'],step['risk']['area'],report['arrived']
        for (scenario,draw),a in first.items():
            if draw%2:continue
            b=first[(scenario,draw+1)]
            assert a['plan']==b['plan'] and a['counts']==b['counts'] and a['stamp']==b['stamp']
            assert a['opportunities']==b['opportunities']
            xa,xb=unpack(a['packed']),unpack(b['packed'])
            changed=(xa!=xb).any(1)
            forced=np.array(a['opportunities']['free'])==0
            p=dict(model_seed=seed,update=update,scenario=scenario,draw_even=draw,
                   changed_stages=np.flatnonzero(changed).tolist(),changed_deterministic_stages=np.flatnonzero(changed&forced).tolist(),
                   severe_discordant=a['severe']!=b['severe'],risk_discordant=a['risk']!=b['risk'],
                   a_severe=a['severe'],b_severe=b['severe'],a_s=a['observed_s'],b_s=b['observed_s'],
                   max_to_min_observed_ratio=max(a['observed_s'],b['observed_s'])/min(a['observed_s'],b['observed_s']))
            if p['severe_discordant']:
                bad,good=(a,b) if a['severe'] else (b,a)
                p.update(bad=bad,good=good)
            pairs.append(p)
    summaries={}
    scopes=[None,*sorted({r['model_seed'] for r in decisions})]
    for model_seed,boundary in [(s,b) for s in scopes for b in
            (21,max(r['update'] for r in decisions if s is None or r['model_seed']==s))]:
        label=('all_models/' if model_seed is None else f'{model_seed}/')+f'updates_1_{boundary}'
        if label in summaries:continue
        allrows=[r for r in decisions if r['update']<=boundary and (model_seed is None or r['model_seed']==model_seed)]
        cold=[r for r in allrows if r['period']==0]
        ps=[p for p in pairs if p['update']<=boundary and (model_seed is None or p['model_seed']==model_seed)]
        sts=[r for r in stage_rows if r['update']<=boundary and r['period']==0 and (model_seed is None or r['model_seed']==model_seed)]
        groups={}
        for resource in ('light_2_4','heavy'):
            for selection,predicate in (
                ('all',lambda r:True),('severe',lambda r:r['severe']),
                ('dominant_severe',lambda r:r['severe'] and r['dominant_service_stage']),
                ('singletons',lambda r:r['count']==1),
                ('rank1_5',lambda r:r['rank']<=5),('rank6_10',lambda r:6<=r['rank']<=10),
                ('rank11_15',lambda r:11<=r['rank']<=15),('rank16_22',lambda r:r['rank']>=16)):
                groups[resource+'_'+selection]=stage_summary([r for r in sts if r['resource']==resource and predicate(r)])
        discordant=[p for p in ps if p['severe_discordant']]
        dominant=[]
        for p in discordant:
            bad=p['bad']; s=bad['dominant_service']
            if s is None:continue
            ids=np.flatnonzero((service==s)&(need!=[2,4]).any(1))
            free=np.array(bad['opportunities']['free'])[ids]
            dominant.append(dict(update=p['update'],scenario=p['scenario'],draw_even=p['draw_even'],
                model_seed=p['model_seed'],service=s,heavy_stages=ids.tolist(),free=free.tolist(),
                all_deterministic=bool((free==0).all()),bad_observed_s=bad['observed_s'],
                good_observed_s=p['good']['observed_s']))
        summaries[label]=dict(actual_update_range_by_model={str(s):[min(r['update'] for r in allrows if r['model_seed']==s),
                                                                  max(r['update'] for r in allrows if r['model_seed']==s)]
                                                           for s in sorted({r['model_seed'] for r in allrows})},
            all_steps=decision_summary(allrows),cold=decision_summary(cold),
            cold_severe=decision_summary([r for r in cold if r['severe']]),
            cold_nonsevere=decision_summary([r for r in cold if not r['severe']]),
            cold_risk=decision_summary([r for r in cold if r['risk']]),
            pairs=len(ps),severe_discordant=sum(p['severe_discordant'] for p in ps),
            risk_discordant=sum(p['risk_discordant'] for p in ps),
            changed_deterministic_stage_pairs=sum(bool(p['changed_deterministic_stages']) for p in ps),
            discordant_bad=decision_summary([p['bad'] for p in discordant]),
            discordant_good=decision_summary([p['good'] for p in discordant]),
            discordant_dominant_services=dominant,
            discordant_dominant_all_heavy_deterministic=sum(d['all_deterministic'] for d in dominant),
            stage_groups=groups,per_stage={str(i):stage_summary([r for r in sts if r['stage']==i]) for i in range(22)},
            cold_by_update={str(i):decision_summary([r for r in cold if r['update']==i]) for i in sorted({r['update'] for r in cold})})
    return dict(source_commit=status['version']['commit'],engine=status['version']['engine'],
        static_catalog_sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                for name in ('simulation/native/scenario.hpp','simulation/native/resource_profile.hpp')},
        input_files=inputs,need=need.tolist(),anonymous_caps=caps.tolist(),summaries=summaries,
        snapshot_max_update=max(r['update'] for r in decisions),gradients=gradients,pairs=pairs,decisions=decisions,
        physical_calls=0,weight_loads=0,policy_samples=0,
        mathematical_opportunity_statement={
            'state':'At each row the physical remaining-capacity multiset equals the anonymous one.',
            'formula':'For each equal-capacity class of size m with planned count k, free placements = k if 0<k<m, else 0; subset choices = C(m,k).',
            'induction':'Selecting k hosts and subtracting this row need changes the multiset by exactly k copies, regardless of physical IDs; same update is applied to the saved anonymous plan.',
            'zero_control':'If all classes have k=0 or k=m, this row is deterministic conditional on its prefix; its placement log-probability term and direct score gradient are zero.',
            'not_global_zero_control':'Earlier physical choices can change the identities in later classes, including deterministic rows.'},
        architectural_observations={
            'quantity_interface':'The saved object is a full anonymous stage-slot packing, not just 22 replica counts.',
            'placement_interface':'PhysicalPlacement.forward receives states and counts only; logits receives the current partial matrix. The saved plan and future per-class stage obligations are not supplied to the score network.',
            'implication':'Additional position score capacity cannot create local alternatives when every current class is forced. Count/position separation must preserve adequate joint placement freedom; otherwise it transfers critical location decisions to earlier rows.',
            'conditional_fix_scope':'Providing residual-plan obligations could improve anticipation, but cannot restore excluded alternatives. This audit does not establish an effective replacement architecture.',
            'cold_flow_features':'At valid=0, ingress rates and derived demand/CPU pressure features are zero by actor.py. Static work, CPU, paths and service identity remain available; no actual arrival spatial distribution is observed.',
            'causality_limit':'Paired cold results identify performance variation across entire placements at fixed counts/plan, not which changed row caused it, nor why training has not removed it.'},
        interpretation=[
            'Exact local opportunity counts, not learned logits or counterfactual performance.',
            'All reconstructed free-placement counts equal the logged policy aggregate.',
            'Given plan and order, capacity class sizes and requested counts are placement invariant.',
            'A locally deterministic late row can move indirectly through earlier stochastic rows.',
            'Dominant-service labels are post-outcome service residence; they do not identify a causal failing stage.',
            'CPU/link busy and shared are separate maxima and may belong to different resources.',
            'Global RAM/SSD fractions use exact totals; physical per-node quota IDs were not logged.',
            'Busy-link mandatory-path checks include only interstage traffic, not wireless or ingress.',
            'Risk partial periods lack service-area decomposition and are retained separately.',
            'First cold pairs share counts, anonymous plan, external scenario and pre-action stamp; later steps need not.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.run)
    (args.run/'position-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for label,data in result['summaries'].items():
        print(label,'pairs',data['pairs'],'discordant severe',data['severe_discordant'])
        for name in ('light_2_4_all','heavy_all','heavy_rank1_5','heavy_rank16_22','heavy_dominant_severe'):
            print(name,data['stage_groups'][name])
