"""Bounded EXP093 sequential orchestration, active-time ledger and reports."""
from datetime import datetime,timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts import exp093_run as r


def freeze_environment():
    """Environment existence is distinct from success of EVERY old model.

    The initial audit's stricter migration flag is preserved in its original file.
    The user's explicit stage-A requirement, not old-model universal success,
    controls permission to learn from random parameters in this environment.
    """
    old=r.calibration_decision();contract=r.register()
    assert old['complete_cases']==18
    candidates=[]
    for item in old['ranking']:
        exists=item['normal'] and any(item['useful'])
        candidates.append(dict(**item,environment_existence=exists,all_old_models_migrate=item['eligible']))
    eligible=sorted([x for x in candidates if x['environment_existence']],key=lambda x:(x['normal_distance'],x['candidate']))
    result=dict(at=r.now(),selected=eligible[0]['candidate'] if eligible else None,ranking=candidates,
        contract=r.fp(contract),basis='Two normal stable calibration cases and at least one safe sustained-shift repair meeting BOTH 20% and 80ms; not universal old-model transfer.',
        original_strict_migration_audit_sha256=r.digest(r.ROOT/'calibration_decision.json'),
        disclosure='The initial implementation conflated all-mature-pair transfer with environment feasibility. User explicitly forbids that gate. Both old-model outcomes are retained; no parameter, random seed, threshold or physical result was changed.')
    path=r.ROOT/'environment_freeze.json'
    if path.exists():
        previous=r.read(path);assert previous['selected']==result['selected'] and previous['contract']==result['contract'];return previous
    r.write(path,result);return result


def sessions():
    path=r.ROOT/'formal_sessions.json'
    return r.read(path) if path.exists() else dict(active_seconds=0.,T_active_seconds=0.,jobs=[])


def prepare_resume(requested):
    state=sessions()
    for entry in state['jobs']:
        if entry['status']!='running':continue
        # A dead parent must never assume its previously launched child is dead.
        if os.name=='nt':
            import ctypes
            handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,entry.get('pid',0))
            if handle:
                code=ctypes.c_ulong();ctypes.windll.kernel32.GetExitCodeProcess(handle,ctypes.byref(code));ctypes.windll.kernel32.CloseHandle(handle)
                if code.value==259:raise RuntimeError(f'Previous child {entry["pid"]} still exists; no duplicate launch')
        if not requested:raise RuntimeError('Unsettled job: use --resume after checking previous process')
        # No reliable monotonic interval survived. Conservatively charge reserved
        # time, rather than resetting the active-time allowance across a crash.
        charged=entry['hard_seconds'];state['active_seconds']+=charged
        if entry['job']=='timing':state['T_active_seconds']+=charged
        entry.update(status='abnormal exit conservatively charged',seconds=charged,end=r.now())
        r.write(r.ROOT/'formal_sessions.json',state)
    pause=r.ROOT/'PAUSE_REQUESTED'
    if pause.exists():
        if not requested:raise RuntimeError('Safe pause marker exists; explicit --resume required')
        pause.unlink()


def run_job(job,seed=0):
    state=sessions();remaining=43200-state['active_seconds']
    if job=='timing':remaining=min(remaining,7200-state['T_active_seconds'])
    if remaining<=120:raise RuntimeError('Insufficient remaining active time; no new job started')
    if any(v['status']=='running' for v in state['jobs']):
        raise RuntimeError('Unsettled previous child: inspect its PID/exit before resuming; do not silently reset time budget')
    dest=r.ROOT/f'logs/{job}.{seed}.log';dest.parent.mkdir(exist_ok=True)
    ident=f'{job}.{seed}';entry=dict(id=ident,job=job,seed=seed,at=r.now(),status='running',hard_seconds=remaining)
    state['jobs'].append(entry);i=len(state['jobs'])-1;r.write(r.ROOT/'formal_sessions.json',state)
    started=time.perf_counter();last_progress=started;stamp=None;reason=None;recent=[]
    with dest.open('ab') as log:
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        p=subprocess.Popen([sys.executable,'-u','-B','scripts/exp093_run.py','--phase','learning_worker','--job',job,'--seed',str(seed)],
                           stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        state['jobs'][i]['pid']=p.pid;r.write(r.ROOT/'formal_sessions.json',state)
        while p.poll() is None:
            elapsed=time.perf_counter()-started
            progress=r.ROOT/'learning_progress.json'
            current=progress.stat().st_mtime_ns if progress.exists() else None
            if current!=stamp:
                stamp=current;last_progress=time.perf_counter()
                try:
                    record=r.read(progress)
                    if record.get('kind')=='end':recent.append(record);recent=recent[-32:]
                except (OSError,ValueError):pass
            remaining_active=remaining-elapsed
            if len(recent)==32 and (r.ROOT/'estimate.json').exists():
                rates=[x['seconds'] for x in recent];avg=sum(rates)/32
                expected=r.read(r.ROOT/'estimate.json')['joint_per_gs' if job=='train' else 'evaluation_per_gs']
                r.write(r.ROOT/'rolling_runtime.json',dict(at=r.now(),job=job,seed=seed,seconds_per_gs=avg,
                    events=sum(x.get('events',0) for x in recent),seconds_per_event=sum(rates)/max(1,sum(x.get('events',0) for x in recent)),remaining_active_seconds=remaining_active))
                if avg>max(3*expected,15):
                    reason='32 observed windows persistently exceed measured speed by >3x and 15s/GS'
                    (r.ROOT/'PAUSE_REQUESTED').write_text(reason,encoding='utf-8')
            # A checkpoint save may be sizeable; allow five minutes, then pause
            # at next episode boundary before an owned-child hard termination.
            if elapsed>remaining-120 or time.perf_counter()-last_progress>300:
                reason='active time exhausted' if elapsed>remaining-120 else 'no physical progress for five minutes'
                (r.ROOT/'PAUSE_REQUESTED').write_text(reason,encoding='utf-8')
            if elapsed>=remaining or time.perf_counter()-last_progress>420:
                p.kill();p.wait();break
            time.sleep(2)
    elapsed=time.perf_counter()-started;state=sessions();state['active_seconds']+=elapsed
    if job=='timing':state['T_active_seconds']+=elapsed
    state['jobs'][i].update(status='complete' if p.returncode==0 else 'stopped/error',seconds=elapsed,exit_code=p.returncode,end=r.now(),reason=reason)
    r.write(r.ROOT/'formal_sessions.json',state)
    if p.returncode:raise RuntimeError(f'{ident} exited {p.returncode}; recoverable checkpoint preserved, log={dest}')


def curves():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=r.ROOT/'figures';dest.mkdir(exist_ok=True)
    results=[r.read(p) for p in sorted((r.ROOT/'calibration').glob('*.json'))]
    if results:
        fig,axes=plt.subplots(2,1,figsize=(12,7))
        for record in results:
            for action in ('0','1'):
                rows=record['arms'][action]['rows'];label=record['case']['id']+'.'+('K' if action=='0' else 'R')
                axes[0].plot([z['period'] for z in rows],[z['reward_raw'] for z in rows],lw=.7,label=label)
                axes[1].plot([z['period'] for z in rows],[z['e2e_completed'] for z in rows],lw=.7)
        axes[0].set(ylabel='Raw Reward');axes[1].set(xlabel='Macro slot (2h), physical window 24s',ylabel='Cohort E2E (s)')
        fig.savefig(dest/'calibration.raw.png',dpi=130,bbox_inches='tight');plt.close(fig)
    for seed in r.SEEDS:
        path=r.ROOT/f'seed{seed}/train.jsonl'
        if not path.exists():continue
        rows=[]
        with path.open(encoding='utf-8') as f:
            for line in f:rows.append(json.loads(line))
        fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
        for ax,field in zip(axes,('reward_raw','true_completed_E2E','p99')):
            values=[z['true_completed_sum']/z['true_completed'] if z.get('true_completed') else float('nan') for z in rows] if field=='true_completed_E2E' else [z[field] for z in rows]
            ax.plot([z['gs'] for z in rows],values,lw=.5);ax.set(ylabel=field)
        axes[-1].set(xlabel='Actual training GS; independent 8-slot episodes')
        fig.savefig(dest/f'{seed}.train.raw.png',dpi=130,bbox_inches='tight');plt.close(fig)
        grouped={}
        for p in (r.ROOT/'evaluation').glob(f'fixed.{seed}.gs*.json'):
            data=r.read(p);gs=int(p.name.split('.gs')[1].split('.')[0]);grouped.setdefault(gs,[]).append(data['metrics'])
        if grouped:
            points=[]
            for gs,ms in sorted(grouped.items()):
                points.append(dict(gs=gs,cases=len(ms),reward=sum(m['reward'] for m in ms)/len(ms),
                    task_e2e=sum(m['task_completed_sum'] for m in ms)/sum(m['completed'] for m in ms),
                    per_case_p99=[m['p99'] for m in ms]))
            r.write(r.ROOT/f'seed{seed}/fixed_summary.json',points)
            fig,ax=plt.subplots(2,1,figsize=(9,5),sharex=True)
            ax[0].plot([m['gs'] for m in points],[m['reward'] for m in points],marker='o');ax[0].set(ylabel='Fixed raw Reward')
            ax[1].plot([m['gs'] for m in points],[m['task_e2e'] for m in points],marker='o');ax[1].set(ylabel='Task weighted E2E (s)',xlabel='Training GS; measured checkpoints only')
            fig.savefig(dest/f'{seed}.fixed.png',dpi=130,bbox_inches='tight');plt.close(fig)


def report(status):
    r.report()
    base=(r.RESEARCH/'AI_RESEARCH_REVIEW.md').read_text(encoding='utf-8')
    freeze=r.read(r.ROOT/'environment_freeze.json') if (r.ROOT/'environment_freeze.json').exists() else None
    lines=['# EXP093 最终目标、实际执行与尚未完成工作','',f'状态：**{status}**；更新时间 {r.now()}。',
      '本轮使用新环境，正式学习收益只能来自同环境initial→last比较。校准成熟模型的结果不是新D/S学习成果。',
      f'冻结环境：{freeze["selected"] if freeze else "校准尚未冻结"}。D/S和T以各自实际证明文件为准。',
      '参数依据：[PARAMETER_BASIS.md](PARAMETER_BASIS.md)；总协议：[PROTOCOL.md](PROTOCOL.md)；条件学习：[LEARNING_PROTOCOL.md](LEARNING_PROTOCOL.md)。',
      '', '|种子|完成训练GS|D更新|S更新|best GS|独立质量通过|','|---|---:|---:|---:|---:|---|']
    for s in r.SEEDS:
        p=r.ROOT/f'seed{s}/proof.json';q=r.ROOT/f'seed{s}/quality.json'
        proof=r.read(p) if p.exists() else {};quality=r.read(q) if q.exists() else {}
        lines.append(f'|{s}|{proof.get("gs","未完成")}|{proof.get("D_updates","未核完")}|{proof.get("S_updates","未核完")}|{proof.get("best_gs","N/A")}|{quality.get("qualified","未评价")}|')
        if quality:
            for i,entry in enumerate(quality['scenes']):
                a,b=entry['initial'],entry['last'];lines.append(f'final{i}: Reward {a["reward"]:.6f}→{b["reward"]:.6f}; 任务E2E {a["task_e2e"]:.6f}→{b["task_e2e"]:.6f}s; P99 {a["p99"]:.6f}→{b["p99"]:.6f}s; last严重/截尾/drop/末残留 {b["severe"]}/{b["censored"]}/{b["dropped"]}/{b["terminal"]}。')
    outcome=r.ROOT/'timing/outcome.json'
    if outcome.exists():lines+=['',f'T实际结果：{r.read(outcome)}。']
    else:lines+=['','T尚未完成：不能把固定周期/KEEP比较或预登记规则称作T已学会。']
    lines+=['',f'校准预算：{r.budget()["calibration"]}。正式阶段活动累计：{sessions()}。',
      f'实际物理计数：{r.read(r.ROOT/"physical_counts.json") if (r.ROOT/"physical_counts.json").exists() else "尚未执行"}。失败与恢复尝试保留在physical_attempts.jsonl。',
      '环境准入修订见ENVIRONMENT_ADMISSION_NOTE.md：严格旧模型双通过结果保留；未修改20%/80ms或任何物理参数，旧模型迁移失败不单独阻止随机D/S学习。',
      '本地模型best/last/resume按阶段保存；模型权重不上传。旧EXP081/086/090/091/092未改动。',
      '复现/恢复：python scripts/exp093_run.py --phase all。安全暂停：python scripts/exp093_run.py --phase pause；恢复：同all命令加--resume，先核验此前子进程已退出。',
      '', '## 原始校准证据与失败配置',base]
    for p in sorted((r.ROOT/'figures').glob('*.png')):lines+=['',f'![{p.name}](../../../{p.as_posix()})']
    (r.RESEARCH/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def backup():
    compact=r.ROOT/'compact';compact.mkdir(exist_ok=True)
    for p in (r.ROOT/'calibration').glob('*.json'):
        data=r.read(p)
        for arm in data['arms'].values():
            arm.pop('ledger',None)
            for row in arm['rows']:
                for field in ('completed_delays','penalized_delays','d_latent','d_mean'):row.pop(field,None)
        r.write(compact/p.name,data)
    for folder in ('evaluation','diagnostic','timing'):
        for p in (r.ROOT/folder).glob('*.json'):
            data=r.read(p)
            if 'rows' in data:
                data.pop('ledger',None);data.pop('raw_components',None)
                for row in data['rows']:
                    for k in ('completed_delays','penalized_delays','d_latent','d_mean'):row.pop(k,None)
                r.write(compact/f'{folder}.{p.name}',data)
            elif 'arms' in data:
                for arm in data['arms'].values():
                    arm.pop('ledger',None)
                    for row in arm['rows']:
                        for k in ('completed_delays','penalized_delays','d_latent','d_mean'):row.pop(k,None)
                r.write(compact/f'{folder}.{p.name}',data)
    fields=('gs','episode','period','reward_raw','e2e_completed','e2e_penalized','p99','requests','completed','true_completed','true_completed_sum','censored','drops','residual_requests','backlog_out','holding_cost','switch_cost','action','active_matrix','old_matrix','s_boundary','profile')
    for p in r.ROOT.glob('seed*/train.jsonl'):
        with p.open(encoding='utf-8') as source,(compact/f'{p.parent.name}.train.jsonl').open('w',encoding='utf-8') as dest:
            for line in source:
                row=json.loads(line);dest.write(json.dumps({k:row[k] for k in fields if k in row},separators=(',',':'))+'\n')
    manifest=[]
    for folder in ('calibration','evaluation','timing'):
        for p in (r.ROOT/folder).glob('*.json'):manifest.append(dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=r.digest(p)))
    for p in r.ROOT.glob('seed*/*.pt'):manifest.append(dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=r.digest(p)))
    r.write(r.ROOT/'local_manifest.json',dict(at=r.now(),files=manifest))
    paths=[Path('configs/exp093_environment.json'),Path('edge_d/calibrated_demand.py'),*Path('scripts').glob('exp093*.py'),*r.RESEARCH.glob('*.md')]
    paths += list(r.ROOT.glob('*.json'))+list(compact.glob('*.json'))+list(compact.glob('*.jsonl'))+list((r.ROOT/'figures').glob('*.png'))
    paths += list(r.ROOT.glob('seed*/proof.json'))+list(r.ROOT.glob('seed*/quality.json'))+list(r.ROOT.glob('seed*/initial.json'))
    for p in (r.ROOT/'timing').glob('*.json'):
        if p.name in ('outcome.json','scales.json'):paths.append(p)
    branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip()
    assert branch=='exp093-recalibrated-joint-learning'
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],text=True).splitlines()
    assert all('EXP093' in p or 'exp093' in p or p=='edge_d/calibrated_demand.py' for p in staged)
    subprocess.run(['git','add','-f','--pathspec-from-file=-','--pathspec-file-nul'],input=b''.join(p.as_posix().encode()+b'\0' for p in paths),check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:
        subprocess.run(['git','commit','-m','EXP093 archive bounded calibration and actual learning status'],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['git','push','-u','origin',branch],check=True,timeout=120)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin',f'refs/heads/{branch}'],text=True,timeout=30).split()[0]
    assert sha==remote
    r.write(r.ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha,remote=remote,branch=branch))


def all_phases():
    status='running'
    try:
        contract=r.register()
        for case in contract['cases']:
            if not (r.ROOT/f'calibration/{case["id"]}.json').exists():r.run_child(case['id'])
        freeze=freeze_environment()
        if not freeze['selected']:
            status='calibration complete; physical joint target not established; D/S and T not launched';return
        from scripts import exp093_learning as learning
        plan=learning.register()
        if not (r.ROOT/'estimate.json').exists():run_job('estimate')
        estimate=r.read(r.ROOT/'estimate.json')
        if not estimate['within_12h']:
            status='measured projected budget exceeds 12h; formal training not started';return
        for seed in r.SEEDS:
            if not (r.ROOT/f'seed{seed}/proof.json').exists():run_job('train',seed)
            if not (r.ROOT/f'seed{seed}/quality.json').exists():run_job('evaluate',seed)
            if len(list((r.ROOT/'diagnostic').glob(f'diagnostic.{seed}.*.json')))<3:run_job('diagnostic',seed)
            report(f'D/S seed {seed} complete')
        qualified=all(r.read(r.ROOT/f'seed{s}/quality.json')['qualified'] for s in r.SEEDS)
        diagnostics=[r.read(p) for p in (r.ROOT/'diagnostic').glob('*.json')]
        repair=any(x['case']['family']=='persistent' and x['absolute_gain']>=.08 and x['relative_gain']>=.20
            and x['arms']['1']['local48h']['task_e2e']<=.45
            and all(x['arms']['1']['local48h'][k]<=x['arms']['0']['local48h'][k] for k in ('severe','censored','dropped','terminal')) for x in diagnostics)
        r.write(r.ROOT/'timing_admission.json',dict(new_DS_quality=qualified,new_candidate_repair=repair,opened=qualified and repair))
        if qualified and repair:
            if not (r.ROOT/'timing/outcome.json').exists():run_job('timing')
            status='complete: D/S and bounded conditional T executed; consult physical criteria, not just completion'
        else:status='complete: D/S executed; new D/S quality or candidate repair evidence insufficient; T not launched'
    except Exception as exc:
        status='stopped/error: '+repr(exc)
        raise
    finally:
        r.write(r.ROOT/'status.json',dict(status=status,at=r.now()))
        curves();report(status)
        try:backup()
        except Exception as exc:r.write(r.ROOT/'backup_error.json',dict(at=r.now(),error=repr(exc)))
