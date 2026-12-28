"""Supplementary, post-registration comparisons and local evidence index."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from research.REBUILD179.analyze import ROOT, ORDER, check, read, write, sha, evaluate as audit
from research.REBUILD179.run_experiments import evaluate


def supplement():
    # These frozen dev panels are additional diagnostics, not the primary comparison.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(evaluate,[('sameT',k)for k in ['G1','L1','G2','L2','S1','S2','S3']]))
    write(ROOT/'audit_sameT_extended.json',audit('sameT',ORDER))


def catalog():
    import torch
    from training.run179 import same
    others=['audit_training','audit_main','audit_ood','audit_dev','audit_sameT',
            'audit_sameT_extended','onsets','audit_actor','credit_audit/summary']
    files=[ROOT/(tag+'.json')for tag in others]
    files.extend([ROOT/'comparison.png',ROOT/'vectors/summary.json'])
    vectors=read(ROOT/'vectors/summary.json')
    check(vectors['verified'] and vectors['batches']==960,'incomplete vectors')
    check(not read(ROOT/'audit_actor.json')['unavailable'],'actor records incomplete')
    expected={'main':(11,5544),'ood':(6,3024),'dev':(12,324),'sameT':(12,324),
              'sameT_extended':(40,1080)}
    summaries={}
    for tag,(n,m) in expected.items():
        panel=tag.split('_')[0]
        data=read(ROOT/('audit_'+tag+'.json'))['results']
        check(len(data)==n and sum(t['total']['periods']for t in data.values())==m,tag)
        for v in data.values():
            check(v['total']['completed']==v['total']['arrived']==v['total']['count'],tag)
        summaries[tag]=dict(periods=m,requests=sum(t['total']['count']for t in data.values()))
        for k in {name.split('_')[0]for name in data}:
            d=ROOT/(panel+'_'+k)
            files.extend([d/'run.json',d/'summary.json'])
            files.extend(d.glob('trace_*.jsonl'))
            files.extend(d.glob('case_*.json'))
    keys=[]
    for k in ORDER:
        d=ROOT/k
        meta=read(d/'run.json')
        keys.append((meta['commit'],meta['key']['dll']))
        check(all(sha(path)==expected for path,expected in meta['key']['source'].items()),k)
        check(read(d/'stop.json')['complete'] and read(d/'latest.json')['step']==96,k)
        files.extend([d/'run.json',d/'updates.jsonl',d/'stop.json'])
        files.extend(d.glob('step_*.pt'))
        files.extend(d.glob('episode_*.npz'))
        check(len(list(d.glob('step_*.pt')))==97 and len(list(d.glob('episode_*.npz')))==96,k)
    check(len(set(keys))==1,'inconsistent training revisions or engines')
    for i in '123':
        read0=lambda g:torch.load(ROOT/(g+i)/'step_0000.pt',weights_only=True,map_location='cpu')['trial']
        p,s=read0('P'),read0('S')
        for field in ('net','credit','rng','optimizer'):
            same(p[field],s[field])
        if i!='3':
            same(p['net'],read0('G')['net'])
    for study in ('credit_P1','bounds_P1','interventions_P1','horizons_P1','recent_P1_v2'):
        d=ROOT/study
        check(read(d/'complete.json')['complete'],study)
        files.extend(d.rglob('*.json'))
        files.extend(d.glob('*.npz'))
    files.extend((ROOT/'credit_audit').glob('*.json'))
    files.extend([ROOT/'verify_freeze01/verified.json',ROOT/'checks01.txt',ROOT/'checks_studies.txt'])
    digest={f.relative_to(ROOT).as_posix():sha(f)for f in sorted(set(files))}
    item=dict(training_commit=keys[0][0],engine_digest=keys[0][1],
              panels=summaries,paired_initial_state_verified=True,
              note='sameT_extended includes original sameT. This index does not hash every physical snapshot.',
              hashes=digest)
    write(ROOT/'evidence.json',item)
    print(len(digest),sha(ROOT/'evidence.json'),summaries)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('supplement','catalog','offline'))
    args=parser.parse_args()
    if args.stage=='supplement':
        supplement()
    elif args.stage=='offline':
        for tag in ('audit_credit','onsets','audit_actor'):
            cmd=[sys.executable,'-B','-u','-m','research.REBUILD179.'+tag]
            if tag=='audit_actor':
                with (ROOT/'audit_actor.json').open('w',encoding='utf8') as output:
                    subprocess.run(cmd,stdout=output,check=True)
            else:
                subprocess.run(cmd,check=True)
    else:
        catalog()
