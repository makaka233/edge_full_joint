"""Read-only history verification and lightweight EXP122 evidence packaging."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path('runs/results/EXP122');DOC=Path('research/EXP122')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def protect():
    before=read(ROOT/'protected_before.json')
    def check(item):
        name,old=item;p=Path(name)
        if not p.is_file():return name,dict(missing=True,match=False)
        actual=dict(bytes=p.stat().st_size,sha256=sha(p))
        return name,dict(**actual,match=actual==old)
    with ThreadPoolExecutor(max_workers=4) as pool:actual=dict(pool.map(check,before['files'].items()))
    changes=[name for name,v in actual.items() if not v['match']]
    after=dict(at=now(),manifest_sha256=sha(ROOT/'protected_before.json'),files=actual,
        checked=len(actual),protected_bytes=sum(x['bytes'] for x in before['files'].values()),changed=changes,passed=not changes)
    write(ROOT/'protected_after.json',after)
    write(ROOT/'protection_summary.json',{k:v for k,v in after.items() if k!='files'})
    assert not changes,changes
    print('Protected history unchanged:',len(actual),'files',after['protected_bytes'],'bytes')


def bundle():
    analysis=read(ROOT/'physical_analysis.json');protection=read(ROOT/'protection_summary.json')
    assert analysis['complete'] and not analysis['errors'] and protection['passed']
    budget=read(ROOT/'physical_budget.json');protocol=read(ROOT/'physical_protocol.json')
    assert budget['attempted']==budget['completed']<=protocol['hard_cap_gs']
    assert all(budget[k]==0 for k in ('D','S','T'))
    files={}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.name in ('artifact_manifest.json','publication.json'):continue
        if any(part in ('tmp','__pycache__') for part in p.relative_to(ROOT).parts):continue
        files[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    write(ROOT/'artifact_manifest.json',dict(at=now(),root=ROOT.as_posix(),files=files,
        exclusion='Only ephemeral tmp/compiler cache, __pycache__, the manifest itself and publication receipt excluded',
        raw_models='No new learned models. EXP115 sources read only; physical snapshots are not policies.'))
    names=['physical_light_evidence.json','physical_raw_series.json','physical_protocol.json','physical_protocol_v1.json','run_source_v1.json',
        'run_source_v2.json','engineering_identity.json','protection_summary.json','physical_budget.json',
        'zero_gs_checks.json','harness_review_zero_gs.json','t_physical_review.json','report_zero_tests.json',
        'd_marginal_selection_static_initial.json']
    (DOC/'evidence').mkdir(parents=True,exist_ok=True)
    for name in names:shutil.copyfile(ROOT/name,DOC/'evidence'/name)
    # Publish every original plot without image changes; preserve its relative path.
    plots=[]
    for source in sorted(ROOT.rglob('*.png')):
        relative=source.relative_to(ROOT);target=DOC/'figures'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        plots.append((relative.as_posix(),files[relative.as_posix()]))
    (DOC/'figures'/'INDEX.md').write_text('# EXP122 original figures\n\n'
        'All plots are copied byte-for-byte from runs/results/EXP122. '
        'No smoothing or omitted negative peaks; independent worlds remain separate. '
        'The failed 135-GS attempt lost its in-memory reward rows; its replacement is explicitly r2, not a reconstruction.\n\n'
        +'\n'.join('- ['+name+']('+name+') — SHA256 `'+meta['sha256']+'`' for name,meta in plots)+'\n',encoding='utf8')
    write(DOC/'evidence'/'local_artifact_index.json',dict(manifest=(ROOT/'artifact_manifest.json').as_posix(),
        sha256=sha(ROOT/'artifact_manifest.json'),files=len(files),bytes=sum(v['bytes'] for v in files.values()),
        snapshots={k:v for k,v in files.items() if k.startswith('snapshots/') and k.endswith('.pkl')},
        raw_curves={k:v for k,v in files.items() if k.endswith('.png')}))
    print('Packaged',len(names),'light evidence files and',len(plots),'unchanged figures; registered',len(files),'local artifacts')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['protect','bundle']);a=p.parse_args()
    protect() if a.mode=='protect' else bundle()
