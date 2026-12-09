"""Package full local archive and GitHub no-model archive; independently verify hashes."""
from __future__ import annotations
import hashlib,json,shutil,tarfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PUBLIC=ROOT/'P35_source_evidence_no_models.tar.xz'
LOCAL=Path('/mnt/data/P35_从零D短训与Reward跳变审计_独立交接包.zip')
P34=Path('/mnt/data/P34_完整矩阵价值泛化与168GS评价_独立交接包.zip')
assert P34.exists()
files=[p for p in ROOT.rglob('*') if p.is_file() and p!=PUBLIC and p.name not in ('.DS_Store','MANIFEST_SHA256.json') and '__pycache__' not in p.parts]
# Exclude model tensors from public GitHub research archive.
public=[p for p in files if not p.name.endswith(('.pt','.pth')) and 'build_handover.py' not in p.parts]
with tarfile.open(PUBLIC,'w:xz') as tar:
    for p in sorted(public):tar.add(p,arcname='P35/'+str(p.relative_to(ROOT)),recursive=False)
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(ROOT/'MANIFEST_SHA256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
files=[p for p in ROOT.rglob('*') if p.is_file() and p!=LOCAL and '__pycache__' not in p.parts]
with zipfile.ZipFile(LOCAL,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
    z.write(P34,P34.name)
    for p in sorted(files):z.write(p,'P35/'+str(p.relative_to(ROOT)))
print('P35 source archive',PUBLIC, PUBLIC.stat().st_size,hashlib.sha256(PUBLIC.read_bytes()).hexdigest())
print('P35 self-contained',LOCAL, LOCAL.stat().st_size,hashlib.sha256(LOCAL.read_bytes()).hexdigest())
# Verify the local full bundle with independent extraction and SHA256.
target=Path('/mnt/data/P35_independent_check');shutil.rmtree(target,ignore_errors=True);target.mkdir(parents=True)
with zipfile.ZipFile(LOCAL) as z:z.extractall(target)
assert (target/P34.name).read_bytes()==P34.read_bytes()
for name,expected in manifest.items():
    p=target/'P35'/name
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected,(name,'bad file')
with tarfile.open(target/'P35'/'P35_source_evidence_no_models.tar.xz') as t:
    member_count=len(t.getmembers())
    assert member_count>=20
print('INDEPENDENT_VERIFIED',len(manifest),'files', 'public members', member_count)
