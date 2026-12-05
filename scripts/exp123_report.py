"""EXP123 read-only evidence audit and unsmoothed plots; never runs physics."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path('runs/results/EXP123')
FIELDS=('reward','task_e2e','task_penalized','p99','censored','severe','holding','initial','switch','total','changes','redeploy','keep','cpu_peak','link_peak')


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()] if Path(p).exists() else []
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(z,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
def close(a,b,label):assert np.isclose(a,b,rtol=1e-9,atol=1e-7),(label,a,b)
def identity(trace):return hashlib.sha256(json.dumps(trace,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def audit(record,full=False):
    rows=record['rows'];metrics=record['metrics'];trace=record['request_trace']
    assert identity(trace)==record['request_identity'],'Request identity mismatch'
    assert len({r[0] for r in trace})==len(trace),'Duplicated request identity'
    byid={r[0]:r for r in trace}
    assert len(record['ledger'])==metrics['requests']==sum(r['requests'] for r in rows)
    for r in record['ledger']:
        assert [r['id'],r['user'],r['arrival'],r['service'],r['access']]==byid[r['id']]
    for r in rows:
        close(r['reward_raw'],-10*(r['e2e_penalized'] or 0)-r['holding_cost']-r['switch_cost'],'original Reward')
        close(r['e2e_penalized'],np.mean(r['penalized_delays']),'penalty numerator/denominator')
        assert len(r['penalized_delays'])==r['requests']
        close(r['score_deadline'],r['end']+8,'original deadline')
    close(metrics['reward'],np.mean([r['reward_raw'] for r in rows]),'mean Reward')
    close(metrics['holding'],sum(r['holding_cost'] for r in rows),'holding cost')
    close(metrics['total'],sum(r['holding_cost']+r['switch_cost'] for r in rows),'total cost')
    actual=[r['finish']-r['arrival'] for r in record['ledger'] if r['finish'] is not None]
    if actual:close(metrics['task_e2e'],np.mean(actual),'completed-request weighted E2E')
    assert metrics['censored']==sum(r['censored'] for r in rows)
    if full:
        assert [r['period'] for r in rows]==list(range(1,169)) and record['true_terminal']
        close(record['observed_until'],168*24+8,'true terminal tail')
    return dict(requests=len(trace),scored_periods=len(rows),original_reward_and_cost_verified=True)


def raw_series(rows):
    result=[];changes=commands=0
    for r in sorted(rows,key=lambda r:r['period']):
        changes+=int(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix'])
        commands+=int(r['action']=='REDEPLOY')
        result.append(dict(period=r['period'],gs=r.get('global_gs'),world=r.get('world'),
            scored='score_deadline' in r,reward=r.get('reward_raw'),e2e=r.get('e2e_completed'),
            penalized=r.get('e2e_penalized'),p99=float(np.quantile(r['penalized_delays'],.99)) if r.get('penalized_delays') else None,
            censored=r.get('censored'),holding=r['holding_cost'],switch=r['switch_cost'],total=r['holding_cost']+r['switch_cost'],
            replicas=sum(r['active_replicas']),changes=changes,redeploy=commands,action=r.get('t_action'),
            q_gap=float(r['q_macro'][1]-r['q_macro'][0]),cpu=sum(q['work_pending'] for q in r['cpu']),
            link=sum(q['work_pending'] for q in r['wired']),rho=r.get('rho'),
            D_version=r.get('D_version'),T_version=r.get('T_version'),S_version=r.get('S_version'),
            S_updates=r.get('S_update',{}).get('optimizer_steps_total'),
            RAM=sum(x[0] for x in r['ram_ssd_used']) if r.get('ram_ssd_used') and isinstance(r['ram_ssd_used'][0],list) else r.get('ram_ssd_used',[None,None])[0],
            SSD=r.get('ram_ssd_used',[None,None])[1]))
    return result


def build(root=ROOT,plots=True):
    protocol=read(root/'protocol.json');records={};training={};train_records={};missing=[];errors=[];sources={};updates={}
    failures=lines(root/'failures.jsonl')
    for name,cfg in protocol['jobs'].items():
        p=root/'jobs'/name/'summary.json'
        if not p.exists():missing.append(name);continue
        sources[p.as_posix()]=sha(p);z=read(p)
        if not z.get('complete',False):missing.append(name)
        try:
            if cfg['mode']=='eval':
                audit(z,cfg['steps']==168)
                assert z['new_gradients']==0 and z['training_gs']==cfg['checkpoint_gs']
                assert z['checkpoint_sha256']==sha(root/cfg['checkpoint'])
                assert len(z['rows'])==cfg['scored_steps']
                if cfg['steps']==25:assert z['observed_until']==25*24 and not z['true_terminal']
                records[name]=z
            else:
                all_rows={}
                for item in lines(root/'raw_steps'/f'{name}.jsonl'):
                    for row in (item['row'],item.get('previous_scored')):
                        if row:all_rows[(row['world'],row['period'])]=row
                worlds=[]
                for world in sorted({key[0] for key in all_rows}):
                    worlds.append(dict(world=world,series=raw_series([r for (w,_),r in all_rows.items() if w==world])))
                physical_records=[]
                for pworld in sorted((root/'jobs'/name).glob('world*.json')):
                    worldz=read(pworld);audit(worldz,True);close(worldz['credit_identity_error'],0,'causal-credit identity')
                    physical_records.append(worldz)
                if z.get('partial_world') and z['partial_world'].get('metrics'):
                    audit(z['partial_world']);assert not z['partial_world']['true_terminal']
                    physical_records.append(z['partial_world'])
                train_records[name]=physical_records
                up=lines(root/'updates'/f'{name}.jsonl');updates[name]=up
                ids=[i for u in up for i in u['distinct_gs']]
                assert len(ids)==len(set(ids)),'Repeated macro experience'
                if z.get('complete'):
                    assert len(ids)==z['training_gs']
                    assert z['counts']['D']==len(up)==z['counts']['T']
                    assert z['counts']['D_candidates']==z['training_gs']
                    assert all(u['D_parameter_delta']>0 and u['value']['parameter_delta']>0 for u in up)
                training[name]=dict(counts=z['counts'],worlds=worlds,updates=len(up),
                    macro_distinct_samples=len(ids),rejected_candidates_learned=sum(u['rejected_candidates'] for u in up),
                    complete=z.get('complete'),hashes=z['hashes'],seconds=z['seconds'])
                if up:
                    credits=[c for u in up for c in u['credits']]
                    executed=sorted(all_rows.values(),key=lambda r:r['global_gs'])
                    commanded=[r['t_action'] for r in executed if r['t_action'] is not None]
                    runs=[]
                    for action in commanded:
                        if runs and runs[-1]['action']==action:runs[-1]['length']+=1
                        else:runs.append(dict(action=action,length=1))
                    training[name]['mechanism']=dict(
                        D_clipped_updates=sum(u['D_grad_norm']>5 for u in up),
                        D_total_updates=len(up),critic_clipped_updates=sum(u['value']['gradnorm']>5 for u in up),
                        absolute_return_target_mean=float(np.mean([abs(c['return_target']) for c in credits])),
                        absolute_behavior_baseline_mean=float(np.mean([abs(c['baseline']) for c in credits])),
                        absolute_advantage_mean=float(np.mean([abs(c['advantage']) for c in credits])),
                        critic_value_MAE_first=up[0]['value']['value_MAE'],critic_value_MAE_last=up[-1]['value']['value_MAE'],
                        critic_Q_MAE_first=up[0]['value']['q_MAE'],critic_Q_MAE_last=up[-1]['value']['q_MAE'],
                        KEEP_commands=commanded.count(0),REDEPLOY_commands=commanded.count(1),command_runs=runs,
                        absolute_Q_gap_mean=float(np.mean([abs(r['q_macro'][1]-r['q_macro'][0]) for r in executed])),
                        tiny_Q_gap_below_1e_3=sum(abs(r['q_macro'][1]-r['q_macro'][0])<1e-3 for r in executed),
                        distinct_versions_used={key:sorted({r[key] for r in executed}) for key in ('D_version','T_version','S_version')},
                        limitation='Factual n-step target error, not counterfactual action regret or full-horizon optimal-Q error; bootstrap bias and changing S remain.')
        except Exception as ex:errors.append(dict(job=name,error=repr(ex)))
    pairs=[];trends=[];initialization={};training_pairs=[]
    seeds=sorted({cfg['seed'] for cfg in protocol['jobs'].values() if cfg['mode']=='train'})
    for seed in seeds:
        train_names=[f'train.{arm}.{seed}' for arm in ('J0','J1')]
        if all(n in train_records for n in train_names):
            a,b=(train_records[n] for n in train_names)
            try:
                assert len(a)==len(b)
                identities=[]
                for left,right in zip(a,b):
                    assert left['request_trace']==right['request_trace'] and left['request_identity']==right['request_identity']
                    assert left['scored_periods']==right['scored_periods']
                    identities.append(left['request_identity'])
                training_pairs.append(dict(seed=seed,exact_exogenous_requests_equal=True,world_identities=identities))
            except Exception as ex:errors.append(dict(job=f'training_pair.{seed}',error=repr(ex)))
        p0=root/'initialization'/f'train.J0.{seed}.json';p1=root/'initialization'/f'train.J1.{seed}.json'
        if p0.exists() and p1.exists():
            a,b=read(p0),read(p1)
            try:
                assert a['from_random'] and b['from_random'] and not a['loaded_mature_checkpoint'] and not b['loaded_mature_checkpoint']
                assert all(a['hashes'][k]==b['hashes'][k] for k in ('D','S','S_target'))
                initialization[str(seed)]=dict(D_S_initial_hashes_equal=True,from_random=True,hashes=a['hashes'])
            except Exception as ex:errors.append(dict(job=f'initial.{seed}',error=repr(ex)))
        for partition,checkpoints in [('val',(0,128,256)),('test',(256,))]:
            for gs in checkpoints:
                a,b=(f'eval.{partition}.{arm}.{seed}.gs{gs}' for arm in ('J0','J1'))
                if a in records and b in records:
                    za,zb=records[a],records[b]
                    try:
                        assert za['request_identity']==zb['request_identity'] and za['request_trace']==zb['request_trace']
                        pairs.append(dict(seed=seed,partition=partition,training_gs=gs,request_identity=za['request_identity'],
                            exact_request_items_equal=True,J0={k:za['metrics'][k] for k in FIELDS},J1={k:zb['metrics'][k] for k in FIELDS},
                            J1_minus_J0={k:zb['metrics'][k]-za['metrics'][k] for k in FIELDS}))
                    except Exception as ex:errors.append(dict(job=f'pair.{partition}.{seed}.{gs}',error=repr(ex)))
        for arm in ('J0','J1'):
            names=[f'eval.val.{arm}.{seed}.gs{g}' for g in (0,128,256)]
            if all(n in records for n in names):
                rr=[records[n] for n in names]
                try:assert all(r['request_trace']==rr[0]['request_trace'] for r in rr)
                except Exception as ex:errors.append(dict(job=f'trend.{arm}.{seed}',error=repr(ex)))
                trends.append(dict(seed=seed,arm=arm,kind='fixed validation: 24 scored GS +1 ordinary settlement',
                    checkpoints=[dict(gs=g,**{k:r['metrics'][k] for k in FIELDS}) for g,r in zip((0,128,256),rr)],
                    final_minus_initial={k:rr[-1]['metrics'][k]-rr[0]['metrics'][k] for k in FIELDS}))
    budget=read(root/'physical_budget.json') if (root/'physical_budget.json').exists() else {}
    if budget:
        if budget['attempted']>protocol['hard_cap_gs']:errors.append(dict(error='Physical cap exceeded'))
        if not missing and budget['attempted']!=budget['completed']:errors.append(dict(error='Uncompleted charged attempt'))
    raw={name:raw_series(z['rows']) for name,z in records.items()}
    out=dict(experiment='EXP123',at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        complete=not missing and not errors,missing=missing,errors=errors,failures=failures,
        physical_budget=budget,new_physics_from_report=0,new_gradients_from_report=0,
        initialization=initialization,training=training,training_pair_identity=training_pairs,validation_trends=trends,paired_comparisons=pairs,
        evaluation_metrics={n:{k:z['metrics'][k] for k in FIELDS} for n,z in records.items()},sources=sources,
        limitations=['24-GS fixed validation is not a full168GS test. Final heldout tests do not select model.',
            '256 trainingGS contain a true168GS world and a continuing88GS world; its last cohort is unscored, not discarded.',
            'J1 shares encoder parameters and has fewer parameters; improvements cannot establish universal sharing benefit.',
            'S retains original own-request reward; simultaneous learning does not imply complete objective agreement.',
            'Raw curves have no smoothing or removed negative peaks. Separate physical worlds are separate lines.'])
    write(root/'learning_analysis.json',out)
    write(root/'learning_raw_series.json',dict(evaluation=raw,training={k:v['worlds'] for k,v in training.items()},updates=updates))
    if plots:out['figures']=make_plots(root,raw,training,updates,trends,pairs);write(root/'learning_analysis.json',out)
    return out


def make_plots(root,raw,training,updates,trends,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=[];folder=root/'figures';folder.mkdir(exist_ok=True)
    fields=[('reward','Original Reward'),('e2e','Scored completed E2E (s)'),('penalized','Penalized E2E (s)'),
        ('p99','Request P99 penalized (s)'),('censored','Censored requests'),('holding','Holding cost'),
        ('total','Total period cost'),('replicas','Copies'),('changes','Actual changes cumulative'),
        ('q_gap','Q(REDEPLOY)-Q(KEEP)'),('cpu','CPU pending (CU)'),('link','Wired pending (Mbit)'),
        ('redeploy','REDEPLOY commands cumulative'),('RAM','Deployed RAM (GiB)'),('SSD','Deployed SSD (GiB)')]
    def save(fig,name):
        path=folder/name;fig.savefig(path,dpi=125);plt.close(fig);output.append(path.as_posix())
    def plot_series(series,name,title,x='period'):
        fig,axes=plt.subplots(5,3,figsize=(15,16),constrained_layout=True)
        for label,rows in series:
            for ax,(field,ylabel) in zip(axes.flat,fields):
                ax.plot([r[x] for r in rows],[np.nan if r[field] is None else r[field] for r in rows],lw=.7,label=label)
                ax.set(xlabel='Actual physical '+('GS' if x=='gs' else 'period'),ylabel=ylabel)
        axes[0,0].legend(fontsize=6);fig.suptitle(title+' | raw unsmoothed; each world separate')
        save(fig,name)
    for name,z in training.items():
        if z['worlds']:plot_series([(w['world'],w['series']) for w in z['worlds']],f'raw_{name}.png',name,x='gs')
    for seed in sorted({p['seed'] for p in pairs}):
        selected=[(n,r) for n,r in raw.items() if n.startswith('eval.test.') and f'.{seed}.' in n]
        if selected:plot_series(selected,f'heldout168_seed{seed}.png',f'Final heldout168 seed{seed}')
        tt=[t for t in trends if t['seed']==seed]
        if tt:
            fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
            for t in tt:
                for ax,key in zip(axes.flat,('reward','task_e2e','task_penalized','p99','total','censored')):
                    ax.plot([z['gs'] for z in t['checkpoints']],[z[key] for z in t['checkpoints']],marker='o',label=t['arm']);ax.set(xlabel='Training GS',ylabel=key)
            axes[0,0].legend();fig.suptitle(f'Seed {seed}: fixed validation only, 24 scored GS, unchanged request stream')
            save(fig,f'validation_trend_seed{seed}.png')
    for name,up in updates.items():
        if not up:continue
        fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
        metrics=[('D_grad_norm','D gradient norm'),('D_parameter_delta','D parameter change'),
            ('value.gradnorm','Critic gradient norm'),('value.value_MAE','State value MAE'),
            ('value.q_MAE','Chosen timing Q MAE'),('value.parameter_delta','Critic parameter change')]
        for ax,(key,label) in zip(axes.flat,metrics):
            def get(z):
                for part in key.split('.'):z=z[part]
                return z
            ax.plot([z['gs'] for z in up],[get(z) for z in up],lw=.8);ax.set(xlabel='Training GS',ylabel=label)
        fig.suptitle(name+' | each real optimizer update');save(fig,f'gradients_{name}.png')
        fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        worldrows=[r for w in training[name]['worlds'] for r in w['series']]
        for ax,key,label in zip(axes,('D_version','T_version','S_version'),('D version used by subsequent actions','T version used by subsequent actions','S version used by subsequent actions')):
            for w in training[name]['worlds']:ax.step([r['gs'] for r in w['series']],[r[key] for r in w['series']],where='post',label=w['world'])
            ax.set(xlabel='Training GS',ylabel=label)
        axes[0].legend(fontsize=6);save(fig,f'used_versions_{name}.png')
        fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
        for ax,key,label in zip(axes[:2],('D_update','T_update'),('Actual D optimizer updates','Actual shared/independent critic updates')):
            ax.step([z['gs'] for z in up],[z[key] for z in up],where='post');ax.set(xlabel='Training GS',ylabel=label)
        observed=[r for r in worldrows if r['S_updates'] is not None]
        axes[2].step([r['gs'] for r in observed],[r['S_updates'] for r in observed],where='post')
        axes[2].plot([training[name]['counts']['gs']],[training[name]['counts']['S']],marker='o')
        axes[2].set(xlabel='Training GS',ylabel='Actual S optimizer updates')
        save(fig,f'actual_updates_{name}.png')
    return output


def self_test():
    # No physical environment or learner imports; invariants reject corrupt evidence.
    trace=[[0,1,0.,0,0]]
    assert identity(trace)!=identity([[0,1,0.,0,1]])
    try:close(-3.,-4.,'mismatch')
    except AssertionError:pass
    else:raise AssertionError('Mismatch accepted')
    print(json.dumps(dict(physical_GS=0,request_identity_contract=True,metric_mismatch_rejected=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test()
    else:
        z=build(plots=not a.no_plots);print(json.dumps({k:z[k] for k in ('complete','missing','errors','physical_budget')}))
        if a.require_complete and not z['complete']:raise SystemExit(1)
