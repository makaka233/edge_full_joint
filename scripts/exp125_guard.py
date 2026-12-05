"""EXP125 identity and historical protection. Never advances physical time."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('runs/results/EXP125')
BASE = '42d935762597b9ef284c27bbcacd68dc769b2f3b'
EDITABLE = {'edge_joint/core_deployment.py', 'edge_joint/joint_action_design.py',
            'edge_joint/core_value.py', 'edge_joint/system_scheduler.py'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')

def before():
    dest=ROOT/'protected_before.json'
    if dest.exists(): raise FileExistsError('Protection baseline is immutable')
    previous=json.loads(Path('runs/results/EXP124/protected_before.json').read_text('utf8'))['files']
    names=set(previous)
    names.update(subprocess.check_output(['git','ls-files'],text=True).splitlines())
    names.update(p.as_posix() for p in Path('runs/results/EXP124').rglob('*')
                 if p.is_file() and 'tmp' not in p.parts)
    names={n for n in names if Path(n).is_file() and n not in EDITABLE
           and not n.startswith(('runs/results/EXP125/','research/EXP125/'))}
    def entry(name):
        return name,dict(bytes=Path(name).stat().st_size,sha256=sha(name))
    with ThreadPoolExecutor(max_workers=4) as pool: files=dict(pool.map(entry,sorted(names)))
    mismatch=[n for n,v in previous.items() if n in files and files[n]!=v]
    if mismatch: raise AssertionError(('Historical EXP124 pre-run protection mismatch',mismatch))
    # Edits to four current learning modules are allowed; their old identities
    # remain recoverable from the verified remote BASE, not silently frozen here.
    sources={n:hashlib.sha256(subprocess.check_output(['git','show',f'{BASE}:{n}'])).hexdigest()
             for n in sorted(EDITABLE)}
    data=dict(at=stamp(),base=BASE,files=files,authorized_learning_source_base_sha256=sources,
              historical_preexisting_mismatch=mismatch,total_bytes=sum(v['bytes'] for v in files.values()))
    write(dest,data)
    write(ROOT/'identity.json',dict(at=stamp(),base=BASE,
        branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],text=True),
        protected_files=len(files),protected_bytes=data['total_bytes'],physical_GS=0))
    print(json.dumps(dict(protected_files=len(files),protected_bytes=data['total_bytes'],physical_GS=0)))

def after():
    data=json.loads((ROOT/'protected_before.json').read_text('utf8'))
    def check(pair):
        name,entry=pair;p=Path(name)
        return name if not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256'] else None
    with ThreadPoolExecutor(max_workers=4) as pool: changed=[x for x in pool.map(check,data['files'].items()) if x]
    out=dict(at=stamp(),count=len(data['files']),passed=not changed,changed=changed)
    write(ROOT/'protection_after.json',out)
    print(json.dumps(out));assert not changed,changed

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['before','after'])
    {'before':before,'after':after}[parser.parse_args().mode]()
