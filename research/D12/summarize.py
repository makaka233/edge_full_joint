"""Assemble the registered D12 runs without imputing unfinished outcomes."""
import json
from hashlib import file_digest
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/results/D12'


def read(folder,name):
    return json.loads((OUT/folder/name).read_bytes())


def run(folder):
    interruption=None
    if (OUT/folder/'interruption.json').exists():
        interruption=read(folder,'interruption.json')
        folder=interruption['continuation']
    summary=read(folder,'summary.json')
    manifest=read(folder,'manifest.json')
    settled=summary['status']=='settled'
    if not settled:
        assert summary['original_return'] is None and summary['mean_ms'] is None
    return dict(folder=folder,interruption=interruption,execution_sha=manifest['sha'],seed=manifest['seed'],
        traffic=manifest['traffic'],train=manifest['train'],status=summary['status'],
        completed_periods=summary['periods'],time_s=summary['time_s'],
        updates=summary['updates'],original_return=summary['original_return'],
        mean_ms=summary['mean_ms'],wall_seconds=summary['wall_seconds'],
        checkpoint=summary['checkpoint'])


if __name__=='__main__':
    training=[run('train-seed20261215'),run('resume02-seed20261215'),run('train-seed20261216')]
    evaluation=[run(f'eval-{version}-{seed}-{traffic}')
        for seed in (20261215,20261216) for traffic in (127211,127212)
        for version in ('before','after')]
    pairs=[]
    for before,after in zip(evaluation[::2],evaluation[1::2]):
        complete=before['status']==after['status']=='settled'
        pairs.append(dict(seed=before['seed'],traffic=before['traffic'],complete=complete,
            reward_delta=after['original_return']-before['original_return'] if complete else None,
            latency_delta_ms=after['mean_ms']-before['mean_ms'] if complete else None))
    report=dict(experiment='D12',training=training,evaluation=evaluation,paired=pairs,
        complete_pairs=sum(p['complete'] for p in pairs),
        training_note='The resume is the same live trajectory, not a new seed or episode.',
        timing_note='Wall-budget pauses are not terminals. Machine load changes pause times.',
        artifact_note='Raw checkpoints and binaries remain local; small receipts are tracked.')
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    artifacts=[]
    for row in training+evaluation:
        for suffix in ('.pt','.chk','.chk.monitor'):
            path=Path(row['checkpoint']).with_suffix(suffix)
            with path.open('rb') as stream:
                digest=file_digest(stream,'sha256').hexdigest()
            artifacts.append(dict(path=path.relative_to(ROOT).as_posix(),
                                  bytes=path.stat().st_size,sha256=digest))
    (OUT/'artifact_manifest.json').write_text(json.dumps(artifacts,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(training=[{k:r[k] for k in ('folder','status','updates','time_s')} for r in training],
        complete_pairs=report['complete_pairs'],settled_evaluations=sum(r['status']=='settled' for r in evaluation))))
