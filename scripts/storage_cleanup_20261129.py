"""Prepare/verify the explicitly authorized 2026-11-29 storage cleanup.

This program does NOT delete files. PowerShell applies its sealed per-file plan.
No simulation, optimizer update, original report rewrite, or source reset occurs.
"""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/results/STORAGE_CLEANUP_20261129'
REVIEW = ROOT / 'research/STORAGE_CLEANUP_20261129/AI_RESEARCH_REVIEW.md'
PROTECTED = {19,23,28,29,37,41,43,55,56,61,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90,91}
# EXP060 is a direct data dependency of the protected EXP061 evaluation.
# EXP062/063 include uncommitted user work. Later missing reports/runners are not inferred.
EXTRA_PROTECTED = {60,62,63,64,65,66,67,68,69,70,71,72,73,74}
RAW_KEYS = {'completed_delays','penalized_delays','penalty_adjusted_delays_seconds',
    'old_matrix','proposed_matrix','active_matrix','cpu','wired','wireless'}
META_WORDS = ('protocol','manifest','proof','summary','audit','registry','contract',
    'initial','status','outcome','complete','continuation','import','recovery','repair')


def rel(p): return p.relative_to(ROOT).as_posix()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(x): return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(dump(x)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''): h.update(b)
    return h.hexdigest()
def safe(p):
    p=p.resolve(strict=True)
    if not p.is_relative_to(ROOT/'runs'): raise ValueError(f'Outside approved runs root: {p}')
    for q in [p,*p.parents]:
        if q==ROOT: break
        if q.is_symlink() or q.stat().st_file_attributes & 0x400: raise ValueError(f'Reparse point: {q}')
    return p
def entry(p,category,**extra):
    safe(p)
    return dict(path=rel(p),bytes=p.stat().st_size,sha256=sha(p),category=category,**extra)
def inventory(paths):
    result={}
    for base in paths:
        if not base.exists(): continue
        for p in ([base] if base.is_file() else base.rglob('*')):
            if p.is_file():
                s=p.stat();result[rel(p)]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    return result
def space():
    total=collections.Counter();count=0
    for d,ds,fs in os.walk(ROOT):
        ds[:]=[x for x in ds if not (Path(d)/x).is_symlink()]
        for f in fs:
            p=Path(d)/f;total[p.relative_to(ROOT).parts[0]]+=p.stat().st_size;count+=1
    return dict(bytes=sum(total.values()),by_root=dict(total),files=count)


def summarize_payload(x):
    import numpy as np
    result=dict(removed_detail=True,sha256=hashlib.sha256(dump(x).encode()).hexdigest(),
                count=len(x) if isinstance(x,(dict,list)) else None)
    if isinstance(x,list) and x and all(type(v) in (int,float) for v in x):
        a=np.asarray(x,dtype=np.float64)
        if not np.isfinite(a).all(): raise ValueError('Non-finite raw array')
        result.update(sum=math.fsum(x),min=float(a.min()),max=float(a.max()),
                      p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)))
    elif isinstance(x,list) and x and all(isinstance(v,list) for v in x):
        try:
            a=np.asarray(x,dtype=np.float64)
            if a.ndim==2 and np.isfinite(a).all():
                result.update(shape=list(a.shape),sum=float(a.sum()),
                    row_sums=a.sum(axis=1).tolist(),column_sums=a.sum(axis=0).tolist())
        except (ValueError,TypeError): pass
    elif isinstance(x,list) and x and all(isinstance(v,dict) for v in x):
        fields=set.intersection(*(set(v) for v in x))
        result['numeric_fields']={k:dict(sum=math.fsum(v[k] for v in x),
             min=min(v[k] for v in x),max=max(v[k] for v in x)) for k in fields
             if all(type(v[k]) in (int,float) and math.isfinite(v[k]) for v in x)}
    return result


def compact(x,removed):
    if isinstance(x,dict):
        out={}
        for k,v in x.items():
            if k in RAW_KEYS and isinstance(v,(list,dict)) and v:
                out[k]=summarize_payload(v);removed[k]+=1
            else:out[k]=compact(v,removed)
        return out
    if isinstance(x,list):return [compact(v,removed) for v in x]
    return x


def retained_signature(x,h=None):
    """Verify every retained leaf, including negative peaks, identities and order."""
    h=h or hashlib.sha256()
    if isinstance(x,dict):
        for k,v in x.items():
            if k in RAW_KEYS and isinstance(v,(list,dict)) and v:continue
            h.update(dump(k).encode());retained_signature(v,h)
    elif isinstance(x,list):
        h.update(str(len(x)).encode())
        for v in x:retained_signature(v,h)
    else:h.update(dump(x).encode()+b'\n')
    return h.hexdigest()


def compact_file(p):
    relative=p.relative_to(ROOT/'runs/results')
    dst=OUT/'compact'/relative
    meta=dst.with_name(dst.name+'.preservation.json')
    original=entry(p,'physical_ledger')
    if meta.exists():
        m=read(meta)
        if m['sha256']==original['sha256'] and sha(dst)==m['compact_sha256']:return m
        raise ValueError(f'Stale compact: {p}')
    dst.parent.mkdir(parents=True,exist_ok=True)
    removed=collections.Counter();rows=0
    if p.suffix=='.jsonl':
        with p.open(encoding='utf8') as src,dst.open('w',encoding='utf8') as out:
            for line in src:
                if not line.strip():continue
                a=json.loads(line);b=compact(a,removed)
                if retained_signature(a)!=retained_signature(b):raise AssertionError('Retained value changed')
                out.write(dump(b)+'\n');rows+=1
        # Re-read the persisted compact rather than only testing the in-memory conversion.
        with p.open(encoding='utf8') as src,dst.open(encoding='utf8') as out:
            originals=(json.loads(l) for l in src if l.strip())
            for a,line in zip(originals,out,strict=True):
                if retained_signature(a)!=retained_signature(json.loads(line)):raise AssertionError('Disk mismatch')
    else:
        a=read(p);b=compact(a,removed);write(dst,b)
        if retained_signature(a)!=retained_signature(read(dst)):raise AssertionError('Disk mismatch')
        rows=1
    m=dict(**original,compact=rel(dst),compact_bytes=dst.stat().st_size,
        compact_sha256=sha(dst),records=rows,removed_fields=dict(removed),
        all_other_values_exact=True,delay_array_statistics='count/sum/min/max/p95/p99 before removal',
        limitation='Request-level arrays are not recoverable from compact; rerun original physics. '
                   'Do not average cohort P99 values into a whole-world P99.')
    write(meta,m)
    return m


def prepare():
    import torch
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'deletion_plan.json').exists():raise ValueError('Plan already sealed; use it, do not silently regenerate')
    tracked=set(subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0'))
    protected_dirs=[ROOT/f'runs/results/EXP{n:03d}' for n in PROTECTED|EXTRA_PROTECTED]
    protected_paths=protected_dirs+[ROOT/'research',ROOT/'configs',ROOT/'edge_d',ROOT/'edge_joint',ROOT/'tests',
        ROOT/'comparison',ROOT/'deepseek_workspace']
    before=inventory(protected_paths)
    write(OUT/'protected_inventory.json',before);write(OUT/'space_before.json',space())
    (OUT/'PATH_INDEX.before.csv').write_bytes((ROOT/'runs/archive/PATH_INDEX.csv').read_bytes())
    metadata_text=[]
    for d in protected_dirs:
        for p in d.rglob('*.json'):
            if p.stat().st_size<3*2**20 and any(w in p.name.lower() for w in META_WORDS):
                metadata_text.append(p.read_text(encoding='utf8',errors='replace').replace('\\\\','/').replace('\\','/'))
    dependency_text='\n'.join(metadata_text)
    def referenced(p,h=None):return rel(p) in dependency_text or (h is not None and h in dependency_text)
    verified_commits={};skips=[];recipes=[];deletions=[];eligible_exps=set();all_candidates=[]
    candidates=[d for d in (ROOT/'runs/results').iterdir() if re.fullmatch(r'EXP\d{3}',d.name)
                and int(d.name[3:]) not in PROTECTED|EXTRA_PROTECTED
                and (ROOT/'research'/d.name/'AI_RESEARCH_REVIEW.md').exists()]
    for d in candidates:
        for p in d.rglob('*resume_latest.pt'):
            if rel(p) in tracked:continue
            try:
                state=torch.load(p,weights_only=True,mmap=True,map_location='cpu')
                history=state.get('source_history',[])
                if not state.get('config') or not history or any(h.get('tracked_dirty') is not False for h in history):
                    raise ValueError('No clean tracked-source/config evidence; dirty alone is not interpreted')
                for h in history:
                    commit=h['commit']
                    if commit not in verified_commits:
                        verified_commits[commit]=subprocess.run(['git','cat-file','-e',commit+'^{commit}'],cwd=ROOT,
                            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
                    if not verified_commits[commit]:raise ValueError(f'Missing source commit {commit}')
                parents=[]
                origin=state.get('origin',{})
                for key,val in origin.items():
                    if isinstance(val,str) and (val.endswith('.pt') or 'runs/' in val.replace('\\','/')):
                        parent=ROOT/val.replace('\\','/')
                        if not parent.is_file():raise ValueError(f'Missing parent {val}')
                        parents.append(entry(parent,'preserved_parent'))
                prefix=p.name[:-len('resume_latest.pt')]
                projections=[p.with_name(prefix+n+'.pt') for n in ['best','last']]
                if not all(q.is_file() for q in projections):raise ValueError('Incomplete best/last projection group')
                recipe=dict(id=rel(p),config=state['config'],origin=origin,source_history=history,
                    episode=state.get('episode'),d_updates=state.get('d_updates'),environment_id=state.get('environment_id'),
                    parents=parents,report=f'research/{d.name}/AI_RESEARCH_REVIEW.md',
                    recovery='Re-execute recorded historical code/config/seed and original physical budget; '
                    'no claim of instant or byte-identical checkpoint restoration. Preserve historical report.',
                    current_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip())
                recipes.append(recipe);eligible_exps.add(d.name)
                for q in [p,*projections]:
                    e=entry(q,'model',recovery_id=rel(p))
                    if referenced(q,e['sha256']):skips.append(dict(path=rel(q),reason='Referenced by protected experiment metadata'))
                    elif rel(q) not in tracked:all_candidates.append(e)
                del state
            except Exception as e:skips.append(dict(path=rel(p),reason=str(e)))
    # Input models for ANY retained regeneration recipe must not be removed.
    parent_paths={x['path'] for r in recipes for x in r['parents']}
    for e in all_candidates:
        if e['path'] in parent_paths:skips.append(dict(path=e['path'],reason='Parent needed by retained regeneration recipe'))
        else:deletions.append(e)
    write(OUT/'model_recovery.json',dict(recipes=recipes,source_commits=verified_commits,skipped=skips))
    print(f'Model eligibility verified: {len(deletions)} files, {sum(e["bytes"] for e in deletions)/2**30:.3f} GiB',flush=True)
    compact_rows=[]
    for exp in sorted(eligible_exps):
        d=ROOT/'runs/results'/exp;count=0
        for p in sorted(d.rglob('*')):
            if not p.is_file() or p.suffix not in ['.json','.jsonl'] or p.stat().st_size<256*1024:continue
            if rel(p) in tracked or any(w in p.name.lower() for w in META_WORDS) or referenced(p):continue
            # Detailed trajectory data only: do not delete arbitrary JSON on an extension match.
            try:
                with p.open(encoding='utf8') as f:x=json.loads(f.readline()) if p.suffix=='.jsonl' else json.load(f)
                def has_detail(v):
                    if isinstance(v,dict):return any(k in RAW_KEYS and isinstance(t,(list,dict)) and t or has_detail(t) for k,t in v.items())
                    if isinstance(v,list):return any(has_detail(t) for t in v)
                    return False
                if not has_detail(x):continue
                del x
                m=compact_file(p)
                if m['compact_bytes']>=.95*m['bytes']:
                    skips.append(dict(path=rel(p),reason='Too little recoverable-detail space saved'));continue
                compact_rows.append(m);deletions.append({k:m[k] for k in ['path','bytes','sha256','category','compact','compact_sha256']});count+=1
            except Exception as e:skips.append(dict(path=rel(p),reason=f'Compaction not verified: {e}'))
        print(f'{exp}: {count} physical records compacted and independently re-read',flush=True)
    write(OUT/'compact_verification.json',compact_rows)
    legacy=ROOT/'runs/archive/legacy'
    preserve={f'runs/archive/legacy/runs/exp016/seed{s}/train.jsonl' for s in [20261113,20261114]}
    preserve|={f'runs/archive/legacy/runs/exp018/main/seed{s}/train.jsonl' for s in [20261113,20261114]}
    for p in legacy.rglob('*'):
        if not p.is_file():continue
        r=rel(p)
        if r.startswith(('runs/archive/legacy/evidence/','runs/archive/legacy/checks/')) or r in preserve or p.parent==legacy:
            continue
        if rel(p) in tracked or referenced(p):skips.append(dict(path=rel(p),reason='Tracked/protected reference'));continue
        deletions.append(entry(p,'legacy'))
    # Index and archive recovery evidence are kept, not claimed to contain deleted weights.
    remote=dict(verified_commit='bc1fb3a35b7fb0601873fdfdab5d65b1080e12de',
        verified_archive_tag='archive/pre-cleanup-evidence-checks',
        limitation='Remote source/compact evidence verified; excluded large weights are not claimed backed up remotely.')
    plan=dict(version=1,root=str(ROOT),scope='runs only',protected_experiments=sorted(PROTECTED|EXTRA_PROTECTED),
        approved_by_user='2026-11-29: 认可，删除; preserve phase milestones and current dependencies',
        remote_recovery=remote,deletions=deletions,skipped=skips,
        planned_bytes=sum(x['bytes'] for x in deletions),prepared_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    write(OUT/'deletion_plan.json',plan)
    categories=collections.Counter()
    for x in deletions:categories[x['category']]+=x['bytes']
    print(dump(dict(plan_files=len(deletions),GiB=plan['planned_bytes']/2**30,
        categories_GiB={k:v/2**30 for k,v in categories.items()},skips=len(skips))),flush=True)


def verify():
    plan=read(OUT/'deletion_plan.json');before=read(OUT/'protected_inventory.json')
    changed=[]
    for name,old in before.items():
        p=ROOT/name
        if not p.is_file() or p.stat().st_size!=old['bytes'] or p.stat().st_mtime_ns!=old['mtime_ns']:changed.append(name)
    if changed:raise AssertionError(f'Protected files changed: {changed[:10]}')
    critical=read(OUT/'critical_models_before.json')
    for name,old in critical.items():
        if sha(ROOT/name)!=old['sha256']:raise AssertionError(f'Critical model changed: {name}')
    receipt=read(OUT/'deletion_receipt.json');deleted=set(x['path'] for x in receipt['deleted'])
    for x in plan['deletions']:
        p=ROOT/x['path']
        if x['path'] in deleted and p.exists():raise AssertionError('Deleted file still exists')
        if 'compact' in x and sha(ROOT/x['compact'])!=x['compact_sha256']:raise AssertionError('Compact changed')
    after=space();write(OUT/'space_after.json',after)
    initial=read(OUT/'space_before.json');by=collections.Counter()
    for x in receipt['deleted']:by[x['category']]+=x['bytes']
    result=dict(protected_file_count=len(before),protected_unchanged=True,
        critical_checkpoint_sha256_verified=len(critical),deleted_files=len(deleted),
        deleted_bytes=sum(x['bytes'] for x in receipt['deleted']),categories_bytes=dict(by),
        failed=receipt.get('failed',[]),before_bytes=initial['bytes'],after_bytes=after['bytes'],
        net_reduction_bytes=initial['bytes']-after['bytes'],simulation_runs=0,training_updates=0)
    write(OUT/'completion.json',result)
    index=ROOT/'runs/archive/PATH_INDEX.csv'
    marker='STORAGE_CLEANUP_20261129'
    if marker not in index.read_text(encoding='utf-8-sig'):
        with index.open('a',encoding='utf8',newline='') as f:
            csv.writer(f).writerow(['runs/archive/legacy + manifest-listed nonmilestone results',
                'runs/results/STORAGE_CLEANUP_20261129/deletion_plan.json',
                'User-authorized deletion; not a move. See receipt/recovery/compact; original mapping retained.'])
    lines=['# 2026-11-29 runs 存储清理回执','',
        f'已删除 {len(deleted)} 个文件，逻辑大小 {result["deleted_bytes"]/2**30:.6f} GiB；计入新增紧凑证据后的净减容 {result["net_reduction_bytes"]/2**30:.6f} GiB。',
        f'项目文件总量 {initial["bytes"]/2**30:.6f} → {after["bytes"]/2**30:.6f} GiB。',
        f'受保护文件 {len(before)} 个，路径、大小及修改时间核验全部不变；未运行仿真或训练。',
        '', '|类别|删除 GiB|','|---|---:|',
        *[f'|{k}|{v/2**30:.6f}|' for k,v in by.items()], '',
        '阶段性成果及附加保护实验：'+', '.join(f'EXP{n:03d}' for n in plan['protected_experiments'])+'。',
        'EXP091仍是清理前的权限错误中断状态，本次未恢复或修改实验。comparison、deepseek_workspace、源码及原研究报告未删除。',
        '', '## 保留与恢复边界',
        'legacy保留evidence、checks、根目录SHA清单及四份现有绘图脚本依赖的训练日志，原路径不变。',
        '非阶段性模型只清理具有完整config、seed、tracked_dirty=False源码历史且Git对象存在的组；必要上游父模型和保护实验显式引用的模型跳过。早期dirty标志含义不明、缺少恢复元数据等文件保留，不据此认定实验无效。',
        '完整账本删前保留全部非详细数组字段；逐GS原Reward、E2E、P99、失败计数、成本及身份不平滑、不删负峰；每个删除时延数组保留数量、和、极值、P95/P99及哈希。所有保留字段均从写盘文件重新核对。不能平均cohort P99作为全世界P99。',
        '紧凑记录不是完整事件快照。已删除权重/请求细节需要按原版本和预算重新训练/仿真；不承诺即时、逐字节复原，不把报告或哈希称作权重备份。',
        '', '## 文件',
        '- deletion_plan.json：逐文件路径、大小、SHA256、类别、保留compact引用。',
        '- deletion_receipt.json：实际删除及失败清单。',
        '- model_recovery.json：配置、seed、来源版本、上游依赖及跳过原因。',
        '- compact/ 与 compact_verification.json：原始指标紧凑数据与完整性核验。',
        '- protected_inventory.json / completion.json：保护范围与完成核验。',
        '- runs/archive/PATH_INDEX.csv：保留旧映射并追加本次删除回执位置。',
        '', '操作脚本只由已封存计划删除文件，PowerShell逐项检查绝对路径、保护名单、大小和SHA256；不递归删除整个runs目录。',
        f'删除失败数量：{len(receipt.get("failed",[]))}。计划跳过项：{len(plan["skipped"])}，具体原因见计划。']
    legacy_bytes=sum(p.stat().st_size for p in (ROOT/'runs/archive/legacy').rglob('*') if p.is_file())
    lines += ['', '## 补充核验与备份',
        f'另核验 {len(critical)} 份成熟/当前关键模型的SHA256，全部一致。Legacy现保留 {legacy_bytes/2**20:.3f} MiB。',
        f'实际删除时间：{receipt["started"]} 至 {receipt["completed"]}（北京时间）；此前完成数据依赖、配置及哈希核验。',
        '本次小于最初20–28GiB估算，原因是保留了不能充分证明可恢复的早期模型、当前依赖及必要完整日志；未为达到估算扩大删除范围。',
        '模型来源涵盖20个历史源码提交，均存在于本地Git，并由记录的origin分支/标签包含；见source_recovery_refs.json。',
        'Git备份包含原始标量曲线preserved_curves.jsonl、逐文件清单、删除回执、恢复配置和完整性证据；本地compact/保留更多摘要。',
        '文件大小为逻辑大小汇总，并非磁盘簇释放量；提交Git备份后.git体积可能略增。',
        '复核命令（更新回执，不再删除）：python scripts/storage_cleanup_20261129.py verify。']
    publication=OUT/'publication.json'
    if publication.exists():
        pub=read(publication)
        lines += [f'清理实现与证据提交：`{pub["evidence_commit"]}`；分支：`{pub["branch"]}`。最终报告在其后归档。']
    REVIEW.parent.mkdir(parents=True,exist_ok=True);REVIEW.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(dump(result))


def refine():
    """Only remove deletion candidates after the final source-dependency audit."""
    path=OUT/'deletion_plan.json'
    plan=read(path)
    if plan.get('dependency_refined'):raise ValueError('Dependency refinement already recorded')
    extra=read(OUT/'additional_dependency_protection.json')
    legacy=ROOT/'runs/archive/legacy'
    keep=[ROOT/p for p in extra['paths']]
    keep += [legacy/'evidence',legacy/'checks']
    keep += list(legacy.glob('*.*'))
    keep += [legacy/f'runs/exp016/seed{s}/train.jsonl' for s in [20261113,20261114]]
    keep += [legacy/f'runs/exp018/main/seed{s}/train.jsonl' for s in [20261113,20261114]]
    protected=read(OUT/'protected_inventory.json')
    protected.update(inventory(keep))
    write(OUT/'protected_inventory.json',protected)
    original_sha=sha(path)
    (OUT/'deletion_plan.before_dependency_refinement.json').write_bytes(path.read_bytes())
    excluded=set(extra['paths'])
    new=[]
    for e in plan['deletions']:
        if e['path'] in excluded:
            plan['skipped'].append(dict(path=e['path'],reason=extra['reason']))
        else:new.append(e)
    plan.update(deletions=new,planned_bytes=sum(e['bytes'] for e in new),
                dependency_refined=True,prior_plan_sha256=original_sha)
    write(path,plan)
    summary=collections.defaultdict(lambda:dict(files=0,bytes=0))
    for e in new:
        key=e['category']+':'+(e['path'].split('/')[2] if e['category']!='legacy' else 'legacy')
        summary[key]['files']+=1;summary[key]['bytes']+=e['bytes']
    write(OUT/'plan_summary.json',summary)
    print(dump(dict(files=len(new),GiB=plan['planned_bytes']/2**30,groups=summary)))


def export_curves():
    """Publish lightweight, unsmoothed scalar rows; local compact retains more detail."""
    plan=read(OUT/'deletion_plan.json')
    count=0
    def rows(x,pointer=''):
        if isinstance(x,dict):
            if any(k in x for k in ('reward_raw','reward_net','e2e_completed')):
                values={k:v for k,v in x.items() if k not in RAW_KEYS and
                        (v is None or isinstance(v,(str,int,float,bool)))}
                for k in ('backlog_in','backlog_out','timing_audit','costs','metrics'):
                    if isinstance(x.get(k),dict):
                        values[k]={a:b for a,b in x[k].items() if b is None or isinstance(b,(str,int,float,bool))}
                yield dict(pointer=pointer,values=values)
            for k,v in x.items():
                if k not in RAW_KEYS:yield from rows(v,pointer+'/'+k)
        elif isinstance(x,list):
            for i,v in enumerate(x):yield from rows(v,pointer+'/'+str(i))
    with (OUT/'preserved_curves.jsonl').open('w',encoding='utf8') as target:
        for e in plan['deletions']:
            if 'compact' not in e:continue
            p=ROOT/e['compact']
            if p.suffix=='.jsonl':
                with p.open(encoding='utf8') as f:
                    for n,line in enumerate(f,1):
                        for r in rows(json.loads(line)):
                            target.write(dump(dict(source=e['path'],line=n,**r))+'\n');count+=1
            else:
                for r in rows(read(p)):
                    target.write(dump(dict(source=e['path'],**r))+'\n');count+=1
    write(OUT/'curve_export.json',dict(rows=count,path=rel(OUT/'preserved_curves.jsonl'),
        sha256=sha(OUT/'preserved_curves.jsonl'),smoothing=False,negative_peaks_removed=False,
        purpose='Lightweight raw scalar curves for Git backup; see local compact for detailed summaries.'))
    print(dump(dict(curve_rows=count,bytes=(OUT/'preserved_curves.jsonl').stat().st_size)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','refine','curves','verify']);args=parser.parse_args()
    os.chdir(ROOT)
    {'prepare':prepare,'refine':refine,'curves':export_curves,'verify':verify}[args.phase]()
