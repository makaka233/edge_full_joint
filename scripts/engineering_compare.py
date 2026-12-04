"""Read-only equivalence evidence; never advances physical time."""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/results/ENGINEERING_CLEANUP'
# Wall-clock profiling is not physical simulated time.
IGNORE={'run','protocol','source_protocol','seconds','candidate_seconds',
        'candidate_decode_seconds','decoder_seconds','wall_seconds','episode_wall_seconds'}

def compare(a,b):
    differences=[];numbers=[]
    def walk(x,y,path=''):
        key=path.rsplit('.',1)[-1]
        if key in IGNORE or ('.profile.' in path and key.endswith('_seconds')):return
        if isinstance(x,dict) and isinstance(y,dict):
            if x.keys()!=y.keys():differences.append([path,'keys',sorted(x.keys()-y.keys()),sorted(y.keys()-x.keys())])
            for k in x.keys()&y.keys():walk(x[k],y[k],path+'.'+k)
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):differences.append([path,'length'])
            for i,(v,w) in enumerate(zip(x,y)):walk(v,w,path+f'[{i}]')
        elif isinstance(x,(float,int)) and isinstance(y,(float,int)):
            numbers.append(abs(x-y))
            if not math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10):differences.append([path,x,y])
        elif x!=y:differences.append([path,x,y])
    walk(a,b)
    return dict(passed=not differences,differences=differences,numbers_compared=len(numbers),max_absolute_difference=max(numbers,default=0))

def main():
    results=[]
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,12),layout='constrained')
    panel=0
    for arm in ('multi','mono'):
        for seed in (20261113,20261117):
            pair=[]
            for variant in ('before','after'):
                f=OUT/f'pair/{variant}/{arm}/seed{seed}/episodes/pair.{variant}.{arm}.{seed}.json'
                pair.append(json.loads(f.read_text(encoding='utf-8')))
            result=compare(*pair);result.update(arm=arm,seed=seed,metrics=pair[1]['metrics'])
            results.append(result)
            for label,z,style in zip(('before','after'),pair,('o-','x--')):
                rows=z['rows'];x=[r['period'] for r in rows]
                axes[panel,0].plot(x,[r['reward_raw'] for r in rows],style,label=label)
                axes[panel,1].plot(x,[1000*r['e2e_penalized'] for r in rows],style,label=label)
            for ax in axes[panel]:ax.set_title(f'{arm} seed{seed}');ax.set_xlabel('scored GS');ax.grid(alpha=.2);ax.legend()
            axes[panel,0].set_ylabel('Original Reward');axes[panel,1].set_ylabel('Penalty E2E (ms)')
            panel+=1
    (OUT/'figures').mkdir(exist_ok=True)
    fig.savefig(OUT/'figures/paired_raw.png',dpi=140);plt.close(fig)
    a=json.loads((OUT/'zero_before.json').read_text(encoding='utf-8'))
    b=json.loads((OUT/'zero_after.json').read_text(encoding='utf-8'))
    value=dict(zero_exact=a==b,paired=results,excluded_only=sorted(IGNORE)+['profile.*_seconds'])
    (OUT/'equivalence.json').write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(zero_exact=a==b,paired=[{k:v for k,v in r.items() if k!='metrics'} for r in results]),indent=2))
    assert a==b and all(r['passed'] for r in results)

if __name__=='__main__':main()
