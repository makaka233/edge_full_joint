"""Finalize EXP123 completed evidence without executing physics."""
from pathlib import Path
import shutil
from scripts.exp123_run import ROOT,DOC,read,write,sha,now,protect

def bundle():
    analysis=read(ROOT/'learning_analysis.json')
    assert analysis['complete'] and not analysis['errors']
    assert read(ROOT/'protection_after.json')['passed']
    files={}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or p.name in ('artifact_manifest.json','publication.json') or p.name.startswith('completion_handler'):continue
        if any(x in ('tmp','__pycache__') for x in p.relative_to(ROOT).parts):continue
        files[p.relative_to(ROOT).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    write(ROOT/'artifact_manifest.json',dict(at=now(),files=files,excluded='ephemeral tmp/cache, manifest, publication receipt and still-running completion handler status/logs'))
    destination=DOC/'evidence';destination.mkdir(exist_ok=True)
    names=['protocol.json','identity.json','zero_gs_tests.json','value_real_world_zero_gs.json','smoke_gate.json',
        'audit_amendment_1_review.json','initial_value_pairing_audit.json','execution_seal_v1.json','execution_seal_v2.json',
        'physical_budget.json','protection_after.json','learning_analysis.json','learning_raw_series.json']
    for name in names:shutil.copyfile(ROOT/name,destination/name)
    figures=[]
    for source in sorted((ROOT/'figures').glob('*.png')):
        target=DOC/'figures'/source.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(source,target)
        figures.append(source.name)
    (DOC/'figures'/'INDEX.md').write_text('# EXP123原始图表\n\n所有图逐字节复制，未平滑、未删除负峰；独立世界分别画线。\n\n'
        +'\n'.join('- ['+n+']('+n+')' for n in figures)+'\n',encoding='utf8')
    write(destination/'local_artifact_index.json',dict(manifest=(ROOT/'artifact_manifest.json').as_posix(),sha256=sha(ROOT/'artifact_manifest.json'),
        files=len(files),bytes=sum(v['bytes'] for v in files.values()),
        models={k:v for k,v in files.items() if k.startswith(('models/','recovery/'))},
        figures={k:v for k,v in files.items() if k.endswith('.png')}))
    print('Registered',len(files),'artifacts; published',len(figures),'unchanged figures')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['protect','bundle']);a=p.parse_args()
    protect() if a.mode=='protect' else bundle()
