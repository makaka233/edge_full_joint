"""Post-hoc learning checkpoints. Never update, resume or select policies."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import sleep
import subprocess
import sys

from research.REBUILD181.evaluate import MAIN, MATCHED, BASE, ROOT
from training.eval180 import _digest, _publish


def check(folder, name, step, anchor):
    report=json.loads((folder/'summary.json').read_text('utf8'))
    cfg=report['config']
    if not (report['complete'] and cfg['source']==name and cfg['step']==step
            and cfg['seeds']==list(MAIN) and cfg['periods']==168 and cfg['modes']==[7]
            and not cfg['fixed'] and not cfg['reference'] and report['temperature']==MATCHED
            and report['weight']==_digest(BASE/name/f'step_{step:04d}.pt')
            and report['dll_sha256']==anchor['dll_sha256'] and len(report['flows'])==3):
        raise ValueError(folder)
    for f,a in zip(report['flows'],anchor['flows']):
        if f['inputs']!=a['inputs'] or f['n']!=a['n'] or f['seed']!=a['seed']:
            raise ValueError('unmatched flow')
        path=folder/f['path']
        rows=list(map(json.loads,path.read_text('utf8').splitlines()))
        if (_digest(path)!=f['sha256'] or len(rows)!=168 or rows[-1]['completed']!=f['n']
                or rows[-1]['arrived']!=f['n'] or not rows[-1]['done']):
            raise ValueError('incomplete or unverified evaluation')
    return dict(**report['aggregate']['7'], individual_ms=[1000*v['mean_s'] for v in report['flows']],
                folder=folder.name, temperature=report['temperature'])


def main():
    p=ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--watch',action='store_true')
    args=p.parse_args()
    anchor=json.loads((BASE/'main_G2'/'summary.json').read_text('utf8'))
    panel={}
    for k in (32,128,256,512,768):
        for src in ('G2','L2'):
            path=BASE/src/f'step_{k:04d}.pt'
            while args.watch and not path.exists():
                sleep(25)
            if not path.exists():
                raise FileNotFoundError(path)
            tag=(f'main_{src}' if k==512 else f'main_{src}_0032' if k==32 else f'matched_{src}_{k:04d}')
            folder=BASE/tag
            if not (folder/'summary.json').is_file():
                if k in (32,512):
                    raise FileNotFoundError(folder)
                cmd=[sys.executable,'-B','-u','-m','training.deployment','evaluate181','--run',tag,
                     '--source',src,'--step',str(k),'--periods','168','--workers',str(args.workers),
                     '--seeds',*map(str,MAIN),'--temp',str(MATCHED)]
                print('start',tag,flush=True)
                subprocess.run(cmd,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
            q=check(folder,src,k,anchor)
            panel.setdefault(src,{})[str(k)]=q
            print(tag,round(1000*q['mean_s'],3),q['severe'],q['peak'],flush=True)
    _publish(BASE/'matched_0768.json',panel)


if __name__=='__main__':
    main()
