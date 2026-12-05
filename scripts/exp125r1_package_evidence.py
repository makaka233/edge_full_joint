"""Lightweight Git evidence and local artifact SHA index; never creates ZIP."""
from pathlib import Path
import gzip
import shutil
from scripts.exp125_guard import sha,write,stamp

ROOT=Path('runs/results/EXP125R1')
DOC=Path('research/EXP125R1')

def main():
    evidence=DOC/'evidence';evidence.mkdir(parents=True,exist_ok=True)
    names=['identity.json','protection_after.json','stage_a_gate.json','zero_gs/pytest.xml',
        'zero_gs/S_state_alias.json','capacity/summary.json','capacity/verification.json',
        'capacity/known_negative_cases.json','capacity/opportunities.json','capacity/quadrature_audit.json',
        'capacity/reproduction_seal.json','capacity/reproduction_verdict.json',
        'value_replay/protocol.json','value_replay/gate_preregistration.json',
        'value_replay/value_gate.json','value_replay/comparison.json','value_replay/negative_diagnosis.json',
        'historical_curves/index.json']
    for name in names:
        source=ROOT/name
        if not source.exists():raise FileNotFoundError('Incomplete evidence: '+str(source))
        target=evidence/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for source in (ROOT/'value_replay').glob('*.*/*'):
        if source.name in ('predictions.jsonl.gz','updates.jsonl.gz','target_revisions.jsonl.gz','run_identity.json','summary.json'):
            target=evidence/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for source in (ROOT/'historical_curves').glob('*.points.json'):
        target=evidence/'historical_curves'/source.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for name in ('panel.jsonl','reproduction.jsonl'):
        target=evidence/'capacity'/(name+'.gz')
        with (ROOT/'capacity'/name).open('rb') as source,target.open('wb') as out:
            with gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as zipped:shutil.copyfileobj(source,zipped)
    for source in ROOT.rglob('*.png'):
        target=DOC/'figures'/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    files={p.as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in ROOT.rglob('*')
           if p.is_file() and 'tmp' not in p.relative_to(ROOT).parts}
    write(evidence/'local_artifact_index.json',dict(at=stamp(),new_physical_GS=0,files=files,
        model_selection='No best model selected. Fixed final offline critics retained per arm/job, not deployment-ready policies.',
        local_large_inputs='Historical EXP123/124 macro states and real queue snapshots remain local; source SHA recorded by protocols.'))
    print(f'Indexed {len(files)} local files; copied lightweight evidence and all raw-point figures.')

if __name__=='__main__':main()
