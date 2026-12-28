"""Read-only REBUILD179 actor audit, after the scheduled experiments.

From the main source root run
    python -B -m research.REBUILD179.audit_actor
The only output is JSON on stdout. No new policy draws, simulations, parameter
updates, checkpoint selection, synthetic worlds or evaluation rollouts.
"""
from copy import deepcopy
from itertools import permutations
import json
import sys

import numpy as np
import torch

from agents.policy179 import STOP, make_inputs
from training.assess179 import checkpoint, policy
from training.interventions179 import SCENES, _cross, _exploration
from training.run179 import ROOT, ORDER, digest, read


MAIN = (179911, 179912, 179913)
STEPS = (0, 32, 64, 96)
T = .2
WINDOWS = dict(all=(1, 96), early=(1, 16), late=(81, 96),
               cold1=(1, 8), cold49=(49, 56))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def div(a, b):
    return float(a/b) if b else None


def stats(seq):
    x = np.array([v for v in seq if v is not None], dtype=float)
    if not x.size:
        return dict(n=0)
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                positive=int((x>0).sum()), negative=int((x<0).sum()),
                scene_se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None)


def piece(x, nodes, stages, od, dwell, forced, pending, arrivals, seconds):
    """Keep stage and node accounting separate. Terminal charge includes drain,
    OD records refer to ordinary boundaries only. Each input row is a deployment.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    check(x.shape == (n,22,32) and np.isin(x,[0,1]).all() and x.any(2).all(), 'placement')
    sizes, cap = stages[:,:,6:8], nodes[:,:,1:3]
    use = x.transpose(0,2,1) @ sizes
    check((use <= cap).all(), 'capacity')
    # Once all rows are covered, an unused site fitting the residual
    # RAM and SSD is necessary and sufficient to continue.
    fits = (sizes[:,:,None,:] <= (cap-use)[:,None,:,:]).all(3)
    compulsory = ~((x==0) & fits).any(axis=(1,2))
    recorded = np.asarray(forced, dtype=bool)
    check(recorded.shape == (n,), 'stop field')
    np.testing.assert_allclose(dwell.sum(), seconds, rtol=3e-8, atol=1e-4)
    np.testing.assert_array_equal(stages[:,:,:3], np.broadcast_to(stages[0,:,:3], (n,22,3)))
    total = od.sum((2,3), dtype=float)
    remote = total - np.trace(od,axis1=2,axis2=3)
    k = x.sum(2)
    return dict(meta=stages[0,:,:3].astype(int), x=x, k=k,
                amount=k[:,:,None]*sizes, capacity=cap, use=use,
                dispatch=total, remote=remote, forced=compulsory,
                stop_disagreement=compulsory != recorded,
                pending=np.asarray(pending), arrivals=int(arrivals), cost=float(dwell.sum()),
                cpu=dwell[:,:704].reshape(n,22,32).sum(2),
                wire=dwell[:,704:2992].reshape(n,22,104).sum(2),
                access=dwell[:,2992:].sum(1))


def profile(pieces):
    def cat(key):
        return np.concatenate([p[key] for p in pieces])
    meta = pieces[0]['meta']
    check(all(np.array_equal(meta,p['meta']) for p in pieces), 'stage order changed')
    k, x, req, cap, use = map(cat, ('k','x','amount','capacity','use'))
    dispatch, remote, forced = map(cat, ('dispatch','remote','forced'))
    pending, cpu, wire = map(cat, ('pending','cpu','wire'))
    n = len(k)
    new = sum(p['arrivals'] for p in pieces)
    norm = 1000./new
    usage = use.sum((0,1))
    capacity = cap.sum((0,1))
    active_count = int((~forced).sum())
    first = meta[:,1]==0
    check(first.sum()==8 and len(set(meta[first,0]))==8, 'unexpected first stages')

    def section(mask):
        amount = req[:,mask].sum((0,1))
        copies = k[:,mask].sum(1)
        visits = dispatch[:,mask].sum()
        return dict(k=float(copies.mean()), k_share=div(copies.sum(), k.sum()),
                    extra_k=float(copies.mean()-mask.sum()),
                    active_k=float(copies[~forced].mean()) if active_count else None,
                    forced_k=float(copies[forced].mean()) if forced.any() else None,
                    ram=float(amount[0]/n), ssd=float(amount[1]/n),
                    ram_used_share=div(amount[0],usage[0]), ssd_used_share=div(amount[1],usage[1]),
                    ram_capacity_share=div(amount[0],capacity[0]), ssd_capacity_share=div(amount[1],capacity[1]),
                    assignments=int(visits), remote_fraction=div(remote[:,mask].sum(), visits),
                    cpu_ms=float(norm*cpu[:,mask].sum()), wire_ms=float(norm*wire[:,mask].sum()))

    per_stage = [dict(stage=i, service=int(b), position=int(j), chain_length=int(h),
                      **section(np.arange(22)==i)) for i,(b,j,h) in enumerate(meta)]
    by_node = []
    for j in range(32):
        a, b = use[:,j].sum(0), cap[:,j].sum(0)
        by_node.append(dict(node=j, k=float(x[:,:,j].sum()/n),
            first_k=float(x[:,first,j].sum()/n), ram=float(a[0]/n), ssd=float(a[1]/n),
            ram_capacity=float(b[0]/n), ssd_capacity=float(b[1]/n),
            ram_utilization=div(a[0],b[0]), ssd_utilization=div(a[1],b[1])))
    total = section(np.ones(22,bool))
    access = float(norm*cat('access').sum())
    cost = float(norm*sum(p['cost'] for p in pieces))
    np.testing.assert_allclose(total['cpu_ms']+total['wire_ms']+access,cost,rtol=1.e-9,atol=1.e-6)
    np.testing.assert_allclose(np.sum([[d['k'],d['ram'],d['ssd']] for d in by_node],0),
                               [total['k'],total['ram'],total['ssd']])
    return dict(n=n, new=new, charge_ms=cost, access_ms=access, peak=int(pending.max()),
                severe=int((pending>10000).sum()), active=active_count, forced=n-active_count,
                active_fraction=active_count/n, forced_fraction=1-active_count/n,
                stop_label_disagreements=int(cat('stop_disagreement').sum()),
                total=total, first=section(first), subsequent=section(~first),
                per_stage=per_stage, per_node=by_node, placement_frequency=x.mean(0).tolist())


def difference(a,b):
    """A minus B. Decompose differences additively, even around zero."""
    keys = ('k','ram','ssd','cpu_ms','wire_ms')
    def delta(u,v):
        return {k: u[k]-v[k] for k in keys}
    first = {str(u['service']):delta(u,v) for u,v in zip(a['per_stage'],b['per_stage'])
             if u['position']==0}
    overall = delta(a['total'],b['total'])
    initial = delta(a['first'],b['first'])
    later = delta(a['subsequent'],b['subsequent'])
    for k in keys:
        np.testing.assert_allclose(sum(v[k] for v in first.values()),initial[k],atol=1.e-6)
        np.testing.assert_allclose(initial[k]+later[k],overall[k],atol=1.e-6)
    return dict(total=overall, first=initial, by_first_service=first, subsequent=later,
                access_ms=a['access_ms']-b['access_ms'], charge_ms=a['charge_ms']-b['charge_ms'],
                forced_fraction=a['forced_fraction']-b['forced_fraction'])


def training(name):
    folder = ROOT/name
    check(read(folder/'stop.json')['complete'], 'incomplete '+name)
    records = [json.loads(line) for line in (folder/'updates.jsonl').read_text('utf8').splitlines()]
    check(len(records)==96, 'updates '+name)
    blocks = []
    for i,r in enumerate(records,1):
        check(r['step']==i and r['group']==name[0] and r['seed']==179000+int(name[1]), 'training identity')
        check((r['block']['stream']==0)==(1<=i<=8 or 49<=i<=56), 'cold split')
        with np.load(folder/r['trace'],allow_pickle=False) as d:
            p = piece(d['action_x'],d['s_nodes'],d['s_stages'],d['y_od'],d['y_dwell'],
                      d['action_forced'],d['y_boundary_pending'],r['arrivals'],r['request_s'])
        check(len(p['x'])==r['scored'] and int(p['forced'].sum())==r['forced']
              and not p['stop_disagreement'].any(), 'training stop or sample count')
        blocks.append(p)
    result = {k:profile(blocks[i-1:j]) for k,(i,j) in WINDOWS.items()}
    check(result['all']['n']==1440 and result['cold49']['n']==120,'sample count')
    result['late_minus_early'] = difference(result['late'],result['early'])
    result['cold49_minus_cold1'] = difference(result['cold49'],result['cold1'])
    return dict(seed=records[0]['seed'], updates_hash=digest(folder/'updates.jsonl'), **result)


def main_panel(name, common):
    folder = ROOT/('main_'+name)
    check(read(folder/'summary.json')['complete'], 'incomplete main '+name)
    result, all_pieces = {}, []
    for scene in MAIN:
        record = read(folder/f'case_0096_{scene}.json')
        rows = [json.loads(line) for line in (folder/record['log']).read_text('utf8').splitlines()]
        check(record['source']==name and record['step']==96 and len(rows)==168 and
              record['completed']==record['arrived'], 'main identity or settlement')
        inputs = [(r['input_hash'],r['arrived']) for r in rows]
        check(common.setdefault(scene, inputs)==inputs, 'different physical inputs')
        seq = {k:[] for k in ('x','nodes','stages','od','dwell')}
        for i,r in enumerate(rows):
            check(r['index']==i and r['seed']==scene, 'main order')
            with np.load(folder/r['trace'],allow_pickle=False) as d:
                check(int(d['fingerprint'][0])==r['input_hash'], 'input mismatch')
                for key in seq:
                    seq[key].append(d[key])
        p = piece(*(np.stack(v) for v in seq.values()), [r['forced'] for r in rows],
                  [r['boundary_pending'] for r in rows],record['arrived'],record['request_s'])
        check(name=='178003' or not p['stop_disagreement'].any(), 'main stop labels')
        result[str(scene)] = profile([p])
        all_pieces.append(p)
    result['pooled'] = profile(all_pieces)
    return result


# Event (A) compares stop to continuation. For B,D the event is choosing
# the second matrix, conditional on one of exactly two suffix outcomes.
DUELS = {
    'A_stop': ('A_continue','A_stop'),
    'B_move': ('B_base','B_move'),
    'D_x0': ('D00','C_D10'), 'D_x1': ('D01','D11'),
    'D_y0': ('D00','D01'), 'D_y1': ('C_D10','D11')
}


def suffix_paths(a,b):
    prefix = np.flatnonzero(a & b)
    for i,x in enumerate((a,b)):
        suffix = np.flatnonzero((a!=b) & (x==1)).tolist()
        check(1<=len(suffix)<=2, 'counterfactual support')
        for tail in permutations(suffix):
            yield i,len(prefix),x,np.r_[prefix,list(tail),STOP].astype(np.int64)


def pair_prob(models, state, prev, z, x0, x1):
    """Independent replay of both orders, including the final STOP."""
    logmass = np.full((len(models),2),-np.inf)
    for i,k,x,path in suffix_paths(x0,x1):
        action = dict(actions=path,x=x,z=z)
        cache = models[0].prepare(state,prev,action)
        for m,model in enumerate(models):
            r = model.replay(state,prev,action,cache=cache)
            lp = float(r['logp'][k:].sum())
            logmass[m,i] = np.logaddexp(logmass[m,i],lp)
    check(np.isfinite(logmass).all(),'invalid suffix probability')
    return [dict(p=float(np.exp(v-np.logaddexp(u,v))), log_mass=[float(u),float(v)])
            for u,v in logmass]


def duel(models, state, prev, data, key, cfg, z):
    left,right = DUELS[key]
    if key != 'A_stop':
        return pair_prob(models,state,prev,z,data[left+'_x'],data[right+'_x'])
    # A natural draw may have stopped at k or continued. The A_stop endpoint
    # always includes the archived common prefix and its optional STOP.
    k = cfg['k']
    prefix = data['A_continue_actions'][:k]
    action = dict(actions=np.r_[prefix,STOP], x=data['A_stop_x'], z=z)
    cache = models[0].prepare(state,prev,action)
    out = []
    for model in models:
        stop = model.replay(state,prev,action,cache=cache)['stop'].numpy()
        check(np.flatnonzero(np.isfinite(stop).all(1))[0]==k, 'A was not first free STOP')
        out.append(dict(p=float(np.exp(stop[k,1])),log_mass=stop[k].tolist()))
    return out


def checkpoint_set():
    native = policy('P1',96)
    def models(net):
        off = deepcopy(net)
        off.interactions = False
        return net,off
    return dict(native=models(native),
                **{str(i):models(policy('P1',i,uniform=True)) for i in STEPS})


def replay_case(record, data, nets):
    state = {k[2:]:a for k,a in data.items() if k.startswith('s_')}
    prev = {k[5:]:a for k,a in data.items() if k.startswith('prev_')}
    encoded = make_inputs(state,prev)
    mu = {step:pair[0](encoded)['mu'].numpy() for step,pair in nets.items()}
    std = float(nets['native'][0].sigma)
    check(abs(float(nets['native'][0].temp)-record['info']['temperature']['native'])<1.e-9,
          'different checkpoint temperature')
    probe = {}
    max_error = 0.
    rows = record['rows']
    for key,(left,right) in DUELS.items():
        cfg = record['info'].get(key[0])
        if cfg is None:
            continue
        src = 'retry'+str(cfg['attempt']) if cfg['attempt'] else 'base'
        observed = data[src+'_z']
        innovation = (observed-mu['native'])/std
        if key=='A_stop':
            np.testing.assert_array_equal(data[src+'_actions'][:cfg['k']],
                                          data['A_continue_actions'][:cfg['k']])
        elif key=='B_move':
            np.testing.assert_array_equal(data[src+'_x'],data['B_base_x'])
        else:
            np.testing.assert_array_equal(data[src+'_x'],data['D00_x'])
        # At the actual final temperature recover the recorded controls first.
        native = duel(nets['native'],state,prev,data,key,cfg,observed)
        if key=='A_stop':
            errors = [abs(native[0]['p']-cfg['p_stop'])]
        else:
            oracle = cfg['odds'] if key=='B_move' else cfg['odds'][list(DUELS).index(key)-2]
            errors = []
            for j,name in enumerate(('full','off')):
                if name in oracle:
                    errors.append(abs(native[j]['p']-oracle[name]['p_change']))
                    errors.extend(abs(np.array(native[j]['log_mass'])-oracle[name]['log_mass']))
        max_error = max(max_error,*errors)
        check(max_error<=1.e-7,'native path verification')
        delta = rows[right]['charge_ms']-rows[left]['charge_ms']
        delta_severe = rows[right]['severe']-rows[left]['severe']
        side = -int(np.sign(delta))
        qualifies = bool(abs(delta)>=2 and side*delta_severe<=0)
        result = dict(attempt=cfg['attempt'], event_minus_alternative_ms=delta,
                      event_minus_alternative_severe=delta_severe, material=qualifies,
                      native=native)
        for mode in ('fixed_z','fixed_noise'):
            history = {}
            for step in STEPS:
                stage = str(step)
                models = nets[stage]
                z = observed if mode=='fixed_z' else mu[stage]+float(models[0].sigma)*innovation
                history[stage] = duel(models,state,prev,data,key,cfg,z)
            result[mode] = {}
            for j,name in enumerate(('full','off')):
                p = [history[str(step)][j]['p'] for step in STEPS]
                logs = [history[str(step)][j]['log_mass'] for step in STEPS]
                result[mode][name] = dict(event_p=p, log_mass=logs,
                    lower_cost_p=[q if side>0 else 1-q for q in p] if side else None,
                    change_toward_lower_cost=side*(p[-1]-p[0]) if side else None,
                    fixed_pair_gain_ms=-delta*(p[-1]-p[0]))
        probe[key] = result
    crosses = {}
    if 'D' in record['info']:
        cells = [rows[k]['charge_ms'] for k in ('D00','C_D10','D01','D11')]
        for mode in ('fixed_z','fixed_noise'):
            crosses[mode] = []
            for i in range(len(STEPS)):
                odds = [{m:dict(p_change=probe[k][mode][m]['event_p'][i]) for m in ('full','off')}
                        for k in ('D_x0','D_x1','D_y0','D_y1')]
                crosses[mode].append(_cross(cells,odds))
    return dict(local=probe,cross=crosses,native_error=max_error)


def summarize_local(cases):
    summary = {}
    for key in DUELS:
        observations = [a['local'][key] for a in cases if key in a['local']]
        result = dict(n=len(observations),material=sum(a['material'] for a in observations),
                      delta_ms=stats(a['event_minus_alternative_ms'] for a in observations))
        for mode in ('fixed_z','fixed_noise'):
            result[mode] = {}
            for kind in ('full','off'):
                tr = [a[mode][kind] for a in observations]
                result[mode][kind] = dict(
                    event_p=[stats(d['event_p'][i] for d in tr) for i in range(len(STEPS))],
                    lower_cost_p=[stats(d['lower_cost_p'][i] for d in tr if d['lower_cost_p'] is not None)
                                  for i in range(len(STEPS))],
                    change=stats(d['change_toward_lower_cost'] for d in tr),
                    material_change=stats(d['change_toward_lower_cost'] for d,a in zip(tr, observations)
                                          if a['material']),
                    fixed_pair_gain_ms=stats(d['fixed_pair_gain_ms'] for d in tr))
        summary[key] = result
    summary['cross'] = {}
    for mode in ('fixed_z','fixed_noise'):
        curves = [c['cross'][mode] for c in cases if mode in c['cross']]
        summary['cross'][mode] = {}
        for direction in ('first','second'):
            summary['cross'][mode][direction] = dict(
                reversal_scenes=sum(curve[0][direction]['reversal'] for curve in curves),
                **{name:[stats(curve[i][direction][name] for curve in curves)
                         for i in range(len(STEPS))]
                   for name in ('full_gain_ms','off_gain_ms','extra_gain_ms','full_response','off_response')})
    return summary


def actual_effects(record, data):
    """Unfiltered archived F arms and paired temperature draws. A new
    continuation seed changes policy randomness only, not demand or origin.
    """
    rows = record['rows']
    check(len({tuple(r['fingerprints']+r['arrivals']) for r in rows.values()})==1,
          'intervention inputs differ')
    for key,row in rows.items():
        d = data[row['physical']+'_dwell']+data[row['follow']+'_dwell']
        np.testing.assert_allclose(d.sum(),row['cost_s'],rtol=3e-8,atol=1e-4)
        np.testing.assert_allclose(d.sum()*1000./row['new'],row['charge_ms'],rtol=3e-8,atol=1.e-6)
        check(row['completed']==row['new']+record['initial']['pending'], 'missing warm completions')
        check(row['next_seed']==rows['base_check' if key.endswith('_check') else 'base']['next_seed'],
              'different continuation draws')
    check(rows['base']['next_seed']!=rows['base_check']['next_seed'],'validation not independent')
    base = rows['base']
    effects = {}
    for key in ('time','anonymous','off'):
        row = rows['F_'+key]
        effects[key] = dict(full_gain_ms=row['charge_ms']-base['charge_ms'],
                            full_severe_delta=base['severe']-row['severe'],
                            changed_bits=int(np.count_nonzero(data['base_x']!=data['F_'+key+'_x'])),
                            kl=sum(record['info']['F'][key]['path_kl'].values()))
    count = record['info']['draws']
    explore = _exploration(rows,count)
    check(explore==record['exploration'], 'opportunity count')
    check(count==3,'not the planned exploration budget')
    summary = {}
    for label,group in explore.items():
        tests = group['tests']
        summary[label] = dict(first_confirmed=group['first_confirmed'],
            hits=sum(t['hit'] for t in tests), confirmed=sum(t['confirmed'] for t in tests),
            candidates=count, validation_hits=sum(t['hit_check'] for t in tests),
            severe=sum(rows[label+str(i)]['severe']>0 for i in range(count)),
            mean_gain_ms=float(np.mean([t['gain_ms'] for t in tests])),
            mean_check_gain_ms=float(np.mean([t['gain_ms_check'] for t in tests])),
            distinct=len({data[label+str(i)+'_x'].tobytes() for i in range(count)}))
    return dict(new=base['new'],F=effects, temperatures=record['info']['temperature'],
                exploration=summary)


def summarize_actual(cases):
    ablations = {}
    for arm in ('time','anonymous','off'):
        rows = [c['F'][arm] for c in cases]
        ablations[arm] = dict(**{k:stats(r[k] for r in rows) for k in rows[0]},
            weighted_gain_ms=float(np.average([r['full_gain_ms'] for r in rows],
                                               weights=[c['new'] for c in cases])))
    exploration = {}
    for label in ('native','broad'):
        draws = [c['exploration'][label] for c in cases]
        totals = {key:sum(d[key] for d in draws)
                  for key in ('hits','confirmed','validation_hits','candidates','severe')}
        exploration[label] = dict(**totals,
            confirmed_fraction=div(totals['confirmed'],totals['candidates']),
            scenes_with_confirmed=sum(d['confirmed']>0 for d in draws),
            first_confirmed_histogram={str(i):sum(d['first_confirmed']==i for d in draws)
                                       for i in (1,2,3,None)},
            **{key:stats(d[key] for d in draws)
               for key in ('mean_gain_ms','mean_check_gain_ms','distinct')})
    exploration['broad_minus_native'] = {k:stats(
        c['exploration']['broad'][k]-c['exploration']['native'][k] for c in cases)
        for k in ('confirmed','hits','mean_gain_ms','mean_check_gain_ms','distinct','severe')}
    return dict(F=ablations,exploration=exploration)


@torch.no_grad()
def mechanism():
    folder = ROOT/'interventions_P1'
    key = read(folder/'study.json')['key']
    for path in ('agents/policy179.py','agents/reach178.py'):
        check(digest(path)==key['inputs'][path], 'changed '+path)
    check(key['study']==digest('training/interventions179.py') and
          key['assess']==digest('training/assess179.py'), 'changed probe or policy loader')
    weights = {str(i):digest(checkpoint('P1',i)) for i in STEPS}
    check(key['actor']==weights['96'], 'changed reference actor')
    nets = checkpoint_set()
    cases = []
    for seed in SCENES:
        path = folder/f'case_{seed}.json'
        record = read(path)
        archive = folder/record['archive']
        check(record['seed']==seed and digest(archive)==record['sha256'], 'incompatible intervention')
        with np.load(archive,allow_pickle=False) as a:
            data = {k:a[k] for k in a.files if k.startswith(('s_','prev_'))
                    or k.endswith(('_x','_actions','_z','_dwell'))}
        item = dict(seed=seed, sha256=digest(path), **actual_effects(record,data))
        required = {'s_routes','s_history','prev_od','base_z'}
        if 'A' in record['info']:
            required.add('A_continue_actions')
        if required.issubset(data):
            item.update(replay_case(record,data,nets))
        else:
            item.update(local={},cross={},native_error=None,
                        unavailable='missing state or prefix; no simulation reconstruction')
        cases.append(item)
    return dict(steps=list(STEPS), uniform_T=T,weights=weights,
                native_replay_error=stats(c['native_error'] for c in cases),
                decisions=summarize_local(cases),**summarize_actual(cases),cases=cases)


def contrasts(training_by_unit, main_by_unit):
    pairs = [(a+str(i),b+str(i)) for a,b,n in
             [('P','S',3),('S','G',2),('P','L',2),('G','L',2)] for i in range(1,n+1)]
    pairs.extend(('P'+str(i),'178003') for i in range(1,4))
    result = {}
    for a,b in pairs:
        row = {}
        if a in training_by_unit and b in training_by_unit:
            row['training'] = {k:difference(training_by_unit[a][k],training_by_unit[b][k])
                               for k in WINDOWS}
        if a in main_by_unit and b in main_by_unit:
            row['main'] = {k:difference(main_by_unit[a][k],main_by_unit[b][k])
                           for k in main_by_unit[a]}
        if row:
            result[a+'-minus-'+b] = row
    return result


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    common, train, evaluation, missing = {}, {}, {}, []
    def complete(name,marker):
        p = ROOT/name/marker
        if not p.is_file() or not read(p).get('complete'):
            missing.append(name)
            return False
        print('Auditing '+name,file=sys.stderr,flush=True)
        return True
    for name in ORDER:
        if complete(name,'stop.json'):
            train[name] = training(name)
    for name in (*ORDER,'178003'):
        if complete('main_'+name,'summary.json'):
            evaluation[name] = main_panel(name,common)
    probes = mechanism() if complete('interventions_P1','complete.json') else None
    result = dict(script_sha256=digest(__file__), training=train, main=evaluation,
                  contrasts=contrasts(train,evaluation), interventions=probes,
                  unavailable=missing, notes=[
        'All windows are inclusive update opportunities. Each training action precedes its update.',
        'A training charge is incremental dwell including old residual work divided by new arrivals.',
        'Main pooled charge uses every arrival in three settled 168-period streams.',
        'Physical use and copies are per deployment. Utilization divides summed use by summed capacity.',
        'Stage indices, service, position and node are zero based. CPU and wire use physical ledger coordinates.',
        'Stage contributions are additive accounting identities. They do not identify causal placement effects.',
        'Forced STOP is recomputed by residual feasibility. OD counts exclude the settlement tail.',
        'Local costs are actual P1 final two-period probes. Earlier policies were never evaluated on their own branches.',
        'Fixed z isolates conditional readout. Fixed noise changes z with each checkpoint mean at common T.',
        'A uses the first free STOP versus one continuation. B,D odds condition on the two permitted suffixes only.',
        'D full/off gain compares context response with the same average choice probability across both contexts.',
        'Positive fixed-pair gain means increased mass on a lower observed cost, not a new deployable policy.',
        'Local material flag requires >=2ms and no increase in severe boundaries. All costs remain in the audit.',
        'F gains are ablated minus full physical cost. Exploration check shares demand and changes only continuation noise.',
        'Summary standard errors use scenes. Independent seed evidence is not available for local P1 interventions.'])
    json.dump(result,sys.stdout,allow_nan=False,ensure_ascii=True,separators=(',',':'))
    print()


if __name__=='__main__':
    main()
