"""EXP125R1 immutable historical inventory; zero physical GS."""
from pathlib import Path
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from scripts.exp125_guard import sha, write, stamp

ROOT=Path('runs/results/EXP125R1')
BASE='8d880169df0c8713e8530b2f65d9e1da52e7205a'
EDITABLE={'edge_joint/core_deployment.py','edge_joint/joint_action_design.py',
          'edge_joint/core_value.py','scripts/exp125_train.py'}

def before():
    dest=ROOT/'protected_before.json'
    if dest.exists():raise FileExistsError(dest)
    prior=json.loads(Path('runs/results/EXP125/protected_before.json').read_text('utf8'))['files']
    names=set(prior)|set(subprocess.check_output(['git','ls-files'],text=True).splitlines())
    names.update(p.as_posix() for p in Path('runs/results/EXP125').rglob('*') if p.is_file())
    names={p for p in names if Path(p).is_file() and p not in EDITABLE}
    def entry(p):return p,dict(bytes=Path(p).stat().st_size,sha256=sha(p))
    with ThreadPoolExecutor(max_workers=4) as pool:files=dict(pool.map(entry,sorted(names)))
    mismatch=[p for p,v in prior.items() if p in files and files[p]!=v]
    if mismatch:raise AssertionError(mismatch)
    data=dict(at=stamp(),base=BASE,files=files,total_bytes=sum(v['bytes'] for v in files.values()),
        authorized_source_base_sha256={p:hashlib.sha256(subprocess.check_output(['git','show',f'{BASE}:{p}'])).hexdigest() for p in sorted(EDITABLE)})
    write(dest,data)
    write(ROOT/'identity.json',dict(at=stamp(),base=BASE,branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','status','--short'],text=True),
        protected_files=len(files),protected_bytes=data['total_bytes'],physical_GS=0))
    print(json.dumps(dict(files=len(files),bytes=data['total_bytes'],physical_GS=0)))

def after():
    data=json.loads((ROOT/'protected_before.json').read_text('utf8'))
    def check(item):
        p,v=item
        return p if not Path(p).is_file() or Path(p).stat().st_size!=v['bytes'] or sha(p)!=v['sha256'] else None
    with ThreadPoolExecutor(max_workers=4) as pool:changed=[p for p in pool.map(check,data['files'].items()) if p]
    out=dict(at=stamp(),count=len(data['files']),passed=not changed,changed=changed)
    write(ROOT/'protection_after.json',out);print(json.dumps(out));assert not changed

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['before','after'])
    globals()[p.parse_args().mode]()
