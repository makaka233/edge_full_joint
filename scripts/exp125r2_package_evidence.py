"""Publish light EXP125R2 raw evidence and an SHA inventory; no archives or models."""
from pathlib import Path
import gzip
import shutil
import subprocess
from scripts.exp125_guard import sha,write,stamp

ROOT=Path('runs/results/EXP125R2')
DOC=Path('research/EXP125R2')


def main():
    if not (ROOT/'stage_a_gate.json').exists():raise RuntimeError('Stage A report is incomplete')
    index={};omitted=[];copied=[]
    for source in sorted(ROOT.rglob('*')):
        if not source.is_file() or 'tmp' in source.relative_to(ROOT).parts:continue
        relative=source.relative_to(ROOT)
        record=dict(bytes=source.stat().st_size,sha256=sha(source))
        index[source.as_posix()]=record
        if source.suffix=='.png':
            target=DOC/'figures'/relative
        elif source.suffix in ('.json','.xml','.txt','.log','.gz','.jsonl') and record['bytes']<=15*1024*1024:
            target=DOC/'evidence'/relative
        else:
            omitted.append(source.as_posix());continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.jsonl':
            target=target.with_suffix('.jsonl.gz')
            with source.open('rb') as src,target.open('wb') as out:
                with gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as dest:shutil.copyfileobj(src,dest)
        else:shutil.copy2(source,target)
        copied.append(dict(source=source.as_posix(),repository=target.as_posix(),sha256=sha(target)))
    write(DOC/'evidence/local_artifact_index.json',dict(at=stamp(),files=index,copied=copied,
        local_only=omitted,new_physical_GS=0,
        source_commit='03f8b5bb41d8877aedeec063a8cae73fe9802c86',
        packaging_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        model_policy='Each fixed arm/job final critic is kept locally. No best selection and no trained deployment policy is claimed.',
        history_inputs='EXP123/124 original states/queues remain local with protocol SHA. Git stores forecasts, targets, gradients, summaries and raw-point figures.'))
    print(f'Indexed {len(index)} files, copied {len(copied)} light evidence files; kept {len(omitted)} large or binary artifacts local.')


if __name__=='__main__':main()
