"""EXP124 read-only evidence finalization; never starts or retries physics.

Called once by the bounded launcher after it exits, or manually at any point.
Incomplete experiments produce explicit missing/unverified results, never a
success receipt. Raw negative peaks and failed attempts are retained.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import hashlib,json
from pathlib import Path
import shutil

import numpy as np

from scripts.exp123_report import audit,raw_series,make_plots

ROOT=Path('runs/results/EXP124');DOC=Path('research/EXP124')
FIELDS=('reward','task_e2e','task_penalized','p99','censored','severe','holding','initial','switch','total','changes','redeploy','keep','cpu_peak','link_peak')

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf8').splitlines() if x.strip()] if Path(p).exists() else []
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def protection(root):
    p=root/'protected_before.json'
    if not p.exists():return dict(verified=False,passed=False,reason='No before-protection manifest')
    before=read(p);changed=[]
    def check(item):
        name,known=item;q=Path(name)
        return name if not q.is_file() or q.stat().st_size!=known['bytes'] or sha(q)!=known['sha256'] else None
    with ThreadPoolExecutor(max_workers=4) as pool:changed=[x for x in pool.map(check,before['files'].items()) if x]
    out=dict(at=now(),verified=True,passed=not changed,changed=changed,count=len(before['files']),before_manifest_sha256=sha(p))
    write(root/'protection_after.json',out);return out


def _training(root,name,summary):
    all_rows={}
    for item in lines(root/'raw_steps'/f'{name}.jsonl'):
        for row in (item['row'],item.get('previous_scored')):
            if row:all_rows[(row['world'],row['period'])]=row
    worlds=[];identities=[]
    for p in sorted((root/'jobs'/name).glob('world*.json')):
        z=read(p);audit(z,True)
        if not np.isclose(z['credit_identity_error'],0,atol=1e-6):raise AssertionError('Macro credit identity failed')
        identities.append(dict(identity=z['request_identity'],trace=z['request_trace'],periods=z['scored_periods']))
        for row in z['rows']:all_rows[(row['world'],row['period'])]=row
    partial=summary.get('partial_world') if summary else None
    if partial and partial.get('metrics'):
        audit(partial);assert not partial['true_terminal']
        identities.append(dict(identity=partial['request_identity'],trace=partial['request_trace'],periods=partial['scored_periods']))
    for world in sorted({key[0] for key in all_rows}):
        worlds.append(dict(world=world,series=raw_series([r for (w,_),r in all_rows.items() if w==world])))
    up=lines(root/'updates'/f'{name}.jsonl');s_updates=lines(root/'s_updates'/f'{name}.jsonl')
    ids=[i for u in up for i in u['distinct_gs']]
    if len(ids)!=len(set(ids)):raise AssertionError('Repeated macro experience in optimizer batches')
    counts=summary.get('counts',{}) if summary else {}
    if not counts:
        # Interrupted jobs still have valid raw evidence but no final summary.
        # Report observed counters without pretending the checkpoint was saved.
        rows=list(all_rows.values())
        counts=dict(gs=max((r.get('global_gs',0) for r in rows),default=0),D=len(up),T=len(up),
            S=max([r.get('S_update',{}).get('optimizer_steps_total',0) for r in rows]
                +[r.get('updates',0) for r in s_updates]+[0]),D_candidates=len(rows),inferred_from_raw=True)
    if summary and summary.get('complete'):
        assert len(ids)==summary['training_gs']==counts['D_candidates']
        assert counts['D']==len(up)==counts['T']
    mechanism={}
    if up:
        mechanism=dict(D_updates=len(up),D_gradient_nonzero=sum(u['D_grad_norm']>0 for u in up),
            D_clipped_updates=sum(u['D_grad_norm']>5 for u in up),
            D_parameter_nonzero=sum(u['D_parameter_delta']>0 for u in up),
            actual_KEEP_candidates_retained=sum(u['rejected_candidates'] for u in up),
            value_MAE_first=up[0]['value']['value_MAE'],value_MAE_last=up[-1]['value']['value_MAE'],
            chosen_Q_MAE_first=up[0]['value']['q_MAE'],chosen_Q_MAE_last=up[-1]['value']['q_MAE'],
            S_real_updates=len(s_updates),
            limitation='Gradient changes and factual return fit are mechanism checks, not independent performance evidence')
    return dict(counts=counts,worlds=worlds,updates=len(up),macro_distinct_samples=len(ids),
        complete=bool(summary and summary.get('complete')),hashes=summary.get('hashes',{}) if summary else {},
        seconds=summary.get('seconds') if summary else None,mechanism=mechanism),up,s_updates,identities


def _metrics(record):return {k:record['metrics'][k] for k in FIELDS}


def paired_result(a,b,reference,alternative):
    """Require actual request identity equality before any paired subtraction."""
    if a['request_identity']!=b['request_identity'] or a['request_trace']!=b['request_trace']:
        raise AssertionError('Paired exogenous request stream differs')
    if a['scored_periods']!=b['scored_periods']:raise AssertionError('Paired scoring horizon differs')
    left,right=_metrics(a),_metrics(b)
    return dict(reference=reference,alternative=alternative,request_identity=a['request_identity'],
        exact_request_items_equal=True,reference_metrics=left,alternative_metrics=right,
        delta={k:right[k]-left[k] for k in FIELDS})


def build(root=ROOT,doc=DOC,plots=True,verify_protection=True,manifest=True):
    root=Path(root);doc=Path(doc);protocol=read(root/'protocol.json')
    missing=[];errors=[];records={};training={};updates={};s_updates={};train_identity={};sources={};diagnostics={}
    failures=lines(root/'failures.jsonl')
    for name,cfg in protocol['jobs'].items():
        path=root/'jobs'/name/'summary.json';z=read(path) if path.exists() else None
        if z is None or not z.get('complete',False):missing.append(name)
        if z is not None:sources[path.as_posix()]=sha(path)
        try:
            if cfg['mode'] in ('train','smoke'):
                training[name],updates[name],s_updates[name],train_identity[name]=_training(root,name,z)
                continue
            if z is None:continue
            if cfg['mode']=='diagnostic':
                diagnostics[name]=z
                if z.get('rows'):audit(z)
                assert z.get('new_gradients',0)==0
                continue
            audit(z,full=cfg['steps']==168)
            assert z['new_gradients']==0 and z['training_gs']==cfg['checkpoint_gs']
            assert z['checkpoint_sha256']==sha(root/cfg['checkpoint'])
            assert len(z['rows'])==cfg['scored_steps']
            if cfg['steps']==25:assert z['observed_until']==600 and not z['true_terminal']
            records[name]=z
        except Exception as ex:errors.append(dict(job=name,error=repr(ex)))
    seeds=sorted({cfg['seed'] for cfg in protocol['jobs'].values() if cfg['mode']=='train'})
    pairs=[];trends=[];initialization={};training_pairs=[]
    for seed in seeds:
        names=[f'train.{arm}.{seed}' for arm in ('A','B','C')]
        if all(train_identity.get(n) for n in names):
            a,b,c=(train_identity[n] for n in names)
            try:
                assert a==b==c,'Training worlds/request identities differ'
                training_pairs.append(dict(seed=seed,exact_exogenous_requests_equal=True,world_identities=[x['identity'] for x in a]))
            except Exception as ex:errors.append(dict(job=f'training_pair.{seed}',error=repr(ex)))
        initial=[root/'initialization'/f'{n}.json' for n in names]
        if all(p.exists() for p in initial):
            a,b,c=(read(p) for p in initial)
            try:
                assert all(z['from_random'] and not z['loaded_mature_checkpoint'] for z in (a,b,c))
                assert a['hashes']['value']==b['hashes']['value']==c['hashes']['value']
                assert a['hashes']['S']==b['hashes']['S']
                assert b['hashes']['D']==c['hashes']['D']
                initialization[str(seed)]=dict(from_random=True,shared_T_equal=True,A_B_old_S_equal=True,B_C_new_D_equal=True,
                    architecture_differences='A/B D and B/C S intentionally differ; their weights cannot be identical')
            except Exception as ex:errors.append(dict(job=f'initialization.{seed}',error=repr(ex)))
        for partition,gs_values in [('val',(0,168,336)),('test',(336,))]:
            for gs in gs_values:
                for reference,alternative in [('A','B'),('B','C'),('A','C')]:
                    na,nb=[f'eval.{partition}.{arm}.{seed}.gs{gs}' for arm in (reference,alternative)]
                    if na not in records or nb not in records:continue
                    try:p=paired_result(records[na],records[nb],reference,alternative)
                    except Exception as ex:errors.append(dict(job=f'pair.{na}.{nb}',error=repr(ex)));continue
                    p.update(seed=seed,partition=partition,training_gs=gs);pairs.append(p)
        for arm in ('A','B','C'):
            selected=[(gs,records[f'eval.val.{arm}.{seed}.gs{gs}']) for gs in (0,168,336) if f'eval.val.{arm}.{seed}.gs{gs}' in records]
            if not selected:continue
            try:
                assert all(z['request_trace']==selected[0][1]['request_trace'] for _,z in selected)
                trend=dict(seed=seed,arm=arm,complete=len(selected)==3,
                    checkpoints=[dict(gs=gs,**_metrics(z)) for gs,z in selected])
                if len(selected)==3:trend['final_minus_initial']={k:selected[-1][1]['metrics'][k]-selected[0][1]['metrics'][k] for k in FIELDS}
                trends.append(trend)
            except Exception as ex:errors.append(dict(job=f'trend.{arm}.{seed}',error=repr(ex)))
    budget=read(root/'physical_budget.json') if (root/'physical_budget.json').exists() else {}
    if budget.get('attempted',0)>protocol['hard_cap_gs']:errors.append(dict(error='Physical hard cap exceeded'))
    if not missing and budget.get('attempted',0)!=budget.get('completed',0):errors.append(dict(error='Uncommitted charged physical attempts remain'))
    protected=protection(root) if verify_protection else dict(verified=False,passed=False,reason='Explicitly skipped in zero-GS report fixture')
    if verify_protection and not protected['passed']:errors.append(dict(error='History protection absent or failed',detail=protected))
    complete=not missing and not errors
    support={}
    for name,a,b in [('new_D','A','B'),('new_S','B','C')]:
        pp=[p for p in pairs if p['partition']=='test' and p['reference']==a and p['alternative']==b]
        support[name]=dict(evaluated_seeds=len(pp),required_seeds=len(seeds),
            paired_reward_and_E2E_positive=bool(len(pp)==len(seeds) and seeds and all(p['delta']['reward']>0 and p['delta']['task_e2e']<0 for p in pp)),
            no_increased_censor_or_P99=bool(len(pp)==len(seeds) and seeds and all(p['delta']['censored']<=0 and p['delta']['p99']<=0 for p in pp)),
            conclusion='Incomplete: no promotion decision' if not complete else 'Directional paired evidence only; see per-seed deltas and failure mechanisms, not convergence proof')
    out=dict(experiment='EXP124',at=now(),complete=complete,missing=missing,errors=errors,failures=failures,
        physical_budget=budget,history_protection=protected,new_physics_from_report=0,new_gradients_from_report=0,
        initialization=initialization,training=training,training_pair_identity=training_pairs,validation_trends=trends,
        paired_comparisons=pairs,evaluation_metrics={name:_metrics(z) for name,z in records.items()},
        diagnostic_results={name:{k:v for k,v in z.items() if k not in ('rows','ledger','request_trace','preceding_cohort')} for name,z in diagnostics.items()},
        unverified_diagnostics=[name for name,z in diagnostics.items() if z.get('unverified') or (z.get('kind')=='S' and z.get('choice') is None)],
        source_identity=read(root/'identity.json') if (root/'identity.json').exists() else None,
        execution_seal_sha256=sha(root/'execution_seal.json') if (root/'execution_seal.json').exists() else None,
        directional_support=support,sources=sources,
        limitations=['336GS is short trainability evidence, not mature convergence.',
            '24 scored GS fixed validation and 168GS final independent test are different estimands.',
            'A/B isolates D replacement; B/C is a whole-S algorithm replacement, not a credit-only ablation.',
            'Chosen-action critic errors are factual fit, not counterfactual optimal-Q regret.',
            'Finite HOLD T forks do not equal autonomous full-horizon Q; no false same-estimand calibration claim.',
            'All physical worlds use separate raw unsmoothed lines; all failures and negative peaks retained.'])
    raw={name:raw_series(z['rows']) for name,z in records.items()}
    write(root/'learning_raw_series.json',dict(evaluation=raw,training={name:z['worlds'] for name,z in training.items()},updates=updates,S_updates=s_updates))
    out['figures']=make_plots(root,raw,training,updates,trends,pairs) if plots else []
    if plots:out['figures']+=extra_plots(root,s_updates,pairs)
    write(root/'learning_analysis.json',out)
    if manifest:out['artifact_manifest']=artifact_manifest(root);write(root/'learning_analysis.json',out)
    handoff(doc,root,out)
    return out


def extra_plots(root,s_updates,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'figures';folder.mkdir(exist_ok=True);names=[]
    for name,rows in s_updates.items():
        if not rows:continue
        fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
        for ax,key in zip(axes.flat,('grad_norm','critic_grad_norm','value_MAE','parameter_delta','entropy','different_request_successors')):
            ax.plot([r['last_global_gs'] for r in rows],[r[key] for r in rows],lw=.8);ax.set(xlabel='Actual training GS',ylabel=key)
        fig.suptitle(name+' | actual global-event S updates, unsmoothed')
        p=folder/f'global_S_updates_{name}.png';fig.savefig(p,dpi=125);plt.close(fig);names.append(p.as_posix())
    final=[p for p in pairs if p['partition']=='test' and (p['reference'],p['alternative']) in [('A','B'),('B','C')]]
    if final:
        fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
        labels=[f"{p['alternative']}-{p['reference']} s{p['seed']}" for p in final]
        for ax,key in zip(axes.flat,('reward','task_e2e','task_penalized','total','p99','censored')):
            ax.bar(labels,[p['delta'][key] for p in final]);ax.axhline(0,color='black',lw=.6);ax.set(ylabel=f'Paired delta {key}');ax.tick_params(axis='x',rotation=25)
        fig.suptitle('Final 168-GS independent test | exact matched requests, all seeds')
        p=folder/'final_paired_differences.png';fig.savefig(p,dpi=125);plt.close(fig);names.append(p.as_posix())
    return names


def artifact_manifest(root):
    files={}
    excluded={'artifact_manifest.json','publication.json','learning_analysis.json','finalize_receipt.json'}
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if not p.is_file() or p.name in excluded or any(part in ('tmp','__pycache__') for part in rel.parts):continue
        if p.name.startswith(('completion_handler','finalizer')):continue
        files[rel.as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    target=root/'artifact_manifest.json';write(target,dict(at=now(),files=files,
        excluded='self, publication/analysis/finalizer receipts and still-running completion-handler files; cache/temp'))
    return dict(path=target.as_posix(),sha256=sha(target),files=len(files),
        models={name:z for name,z in files.items() if name.startswith(('models/','recovery/'))})


def handoff(doc,root,out):
    """Generate result section independently; never overwrite the main handoff."""
    doc.mkdir(parents=True,exist_ok=True)
    lines_=['# EXP124自动结果交接','',f"更新时间：{out['at']}",'',
        '**登记实验已结束且数据/保护审计通过；算法验收仍取决于下列收益及未验证项。**' if out['complete'] else '**本轮尚未完整完成；以下缺项均未验证，不作晋级结论。**','',
        f"物理预算：{out['physical_budget']}。本报告新增物理GS=0，梯度=0。",'',
        f"未完成任务：{', '.join(out['missing']) or '无'}",f"数据审计错误：{out['errors']}",
        f"未验证诊断：{out['unverified_diagnostics']}",
        f"保留工程失败记录：{len(out['failures'])}条。",'',
        '## 最终168GS逐种子配对结果','',
        '|种子|比较|Δ原Reward|Δ完成E2E秒|Δ惩罚E2E秒|Δ总费用|ΔP99秒|Δ截尾|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for p in out['paired_comparisons']:
        if p['partition']!='test':continue
        d=p['delta'];lines_.append(f"|{p['seed']}|{p['alternative']}−{p['reference']}|{d['reward']:.6g}|{d['task_e2e']:.6g}|{d['task_penalized']:.6g}|{d['total']:.6g}|{d['p99']:.6g}|{d['censored']}|")
    lines_+=['','Δ为后者减参考；Reward上升、E2E下降才是方向性改善，费用下降但时延上升属于权衡。两种子不足以证明最终收敛或普遍优越。','',
        '## 机制与证据边界','']+['- '+x for x in out['limitations']]
    lines_+=['','## 数据与复现','',f"原始结果：`{root.as_posix()}/learning_raw_series.json`；审计：`{root.as_posix()}/learning_analysis.json`。",'',
        '命令：`python -B -m scripts.exp124_finalize --require-complete`。即使未完成也会输出完整缺项和已有原始图，但返回非零状态；不会补跑或换种子。',
        '暂停：`python -B -m scripts.exp124_run pause`；恢复：`python -B -m scripts.exp124_run resume`。恢复必须匹配封存源码与协议；未提交物理尝试禁止自动重跑。','',
        '所有模型/恢复状态SHA记录在artifact_manifest.json；best仅由固定验证选择，最终独立测试固定使用GS336。','',
        '## 原始图表','']
    for f in out['figures']:lines_.append(f'- `{f}`')
    (doc/'AUTO_RESULTS.md').write_text('\n'.join(lines_)+'\n',encoding='utf8')
    if (root/'learning_analysis.json').exists():
        evidence=doc/'evidence';evidence.mkdir(exist_ok=True)
        # Only small result/protocol evidence belongs in source control.
        for name in ('protocol.json','learning_analysis.json','protection_after.json','physical_budget.json'):
            if (root/name).exists():shutil.copyfile(root/name,evidence/name)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');ap.add_argument('--no-plots',action='store_true')
    ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--doc',type=Path,default=DOC)
    args=ap.parse_args();z=build(args.root,args.doc,not args.no_plots)
    print(json.dumps({k:z[k] for k in ('complete','missing','errors','physical_budget')},ensure_ascii=False))
    if args.require_complete and not z['complete']:raise SystemExit(1)


if __name__=='__main__':main()
