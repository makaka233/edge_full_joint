"""Post-hoc diagnostics for early low latency. Never alters a training model."""
import json
from pathlib import Path
import subprocess
import sys

BASE=Path(__file__).resolve().parents[2]/'runs/results/REBUILD182'


def read(path):
    return json.loads(path.read_text('utf8'))


def check(src,step,kind):
    ref=read(BASE/f'dev_{src}_{step:04d}'/'summary.json')
    label=f'{kind}_{src}_{step:04d}'
    folder=BASE/label
    cmd=[sys.executable,'-B','-m','training.deployment','evaluate182','--source',src,'--step',str(step),
         '--run',label,'--seeds','182811','182812','182813','--periods','12','--workers','2']
    if kind=='reduced':
        cmd+=['--temp','0.2','--ablate','base']
    if not (folder/'summary.json').exists():
        print('evaluating',label,flush=True)
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    q=read(folder/'summary.json')
    assert q['complete'] and q['dll_sha256']==ref['dll_sha256'] and q['weight']==ref['weight']
    assert q['config']['ablate']==('base' if kind=='reduced' else 'none')
    assert q['config']['temp']==(.2 if kind=='reduced' else None)
    assert [f['inputs'] for f in ref['flows']]==[f['inputs'] for f in q['flows']]
    a=ref['aggregate']['7']
    b=q['aggregate']['7']
    data=dict(name=label,temp=q['temperature'],original=a['mean_s'],alternative=b['mean_s'],
              severe=[a['severe'],b['severe']],copies=[a['mean_k'],b['mean_k']],
              forced=[a['forced'],b['forced']],n=a['n'])
    print(label,round(a['mean_s']*1000,3),round(b['mean_s']*1000,3),data['severe'],flush=True)
    return data


if __name__=='__main__':
    rows=[check(s,32,'behaviour') for s in ['G1','G2','L1','L2']]
    rows.extend(check(s,k,'reduced') for k in [32,128] for s in ['G1','G2'])
    (BASE/'early_diagnosis.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
