"""Cross-check every recorded placement, paired input and cost. Plot raw Rewards."""
import argparse
import hashlib
import json
import math
import sys

import numpy as np

from evaluate import AGENTS, BASE, CHECKS, DEV, MAIN, ROOT, EXTENDED, MATCHED


sys.path.insert(0,str(ROOT))
from research.REBUILD180 import plot as chart, audit as ledger
ledger.BASE = chart.ROOT = BASE
read = ledger.read
sha = ledger.sha
expect = ledger.require


def evaluation(name, source, step, main, registry):
    folder = BASE/name
    s = read(folder/'summary.json')
    cfg = s['config']
    seeds, periods = (MAIN,168) if main else (DEV,12)
    expected_temp = (MATCHED if step==32 else None) if main else .2
    expect(cfg['seeds']==list(seeds) and cfg['step']==step and cfg['periods']==periods
           and cfg['source']==source and cfg['modes']==[7] and s['complete']
           and not cfg['fixed'] and not cfg['reference'] and cfg['temp']==expected_temp
           and s['weight']==sha(BASE/source/f'step_{step:04d}.pt'),name)
    expect([v['seed'] for v in s['flows']]==list(seeds),name)
    for f in s['flows']:
        path = folder/f['path']
        expect(sha(path)==f['sha256'] and f['mode']==7, path)
        raw = [json.loads(x) for x in path.read_text('utf8').splitlines()]
        expect(len(raw)==periods and raw[-1]['completed']==raw[-1]['arrived']==f['n'],path)
        h = hashlib.sha256()
        for j,v in enumerate(raw):
            expect(v['index']==j and v['done']==(j==periods-1) and v['seed']==f['seed']
                   and v['mode']==7 and not v['reused'],path)
            h.update((' '.join(str(v[k]) for k in ('seed','mode','index','draw','fingerprint','arrived',
                                                      'frame','network'))+'\n').encode())
            x = np.unpackbits(np.frombuffer(bytes.fromhex(v['x_hex']), dtype=np.uint8)).reshape(22,32)
            expect(np.all(x.sum(1)>0) and x.sum(1).tolist()==v['copies'],path)
        expect(h.hexdigest()==f['inputs']==registry.setdefault(f['seed'],f['inputs']),path)
        expect(math.isclose(sum(v['request_s'] for v in raw),f['request_s'],rel_tol=2e-8)
               and sum(v['pending']>10000 for v in raw)==f['severe'],path)
    a = s['aggregate']['7']
    expect(sum(f['n'] for f in s['flows'])==a['n'] and math.isclose(
        sum(f['request_s'] for f in s['flows'])/a['n'], a['mean_s'],rel_tol=2e-8),name)
    return dict(**a,individual_ms=[1000*f['mean_s'] for f in s['flows']],
                copies=[f['mean_k'] for f in s['flows']],
                inference_ms=1000*sum(f['inference_s'] for f in s['flows'])/periods/len(seeds))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit',type=int,default=512,choices=CHECKS[1:]+EXTENDED)
    p.add_argument('--sources',nargs='+',choices=AGENTS)
    args = p.parse_args()
    allowed = AGENTS if args.limit <= 512 else ('G2','L2')
    args.sources = args.sources or allowed
    if not set(args.sources).issubset(allowed) or len(set(args.sources)) != len(args.sources):
        p.error('Select distinct sources with the requested training length')
    results, registry, scenes = {}, {}, {}
    for src in args.sources:
        n = int(src[1])
        meta = read(BASE/src/'run.json')
        expect(meta['config']['seed']==181000+n and meta['config']['mode']==7
               and meta['config']['variant']==('gat' if src[0]=='G' else 'shared')
               and meta['scenes']==scenes.setdefault(n,meta['scenes']),src)
        v = results[src] = ledger.training(src,args.limit)
        v['dev'] = {k:evaluation(f'dev_{src}_{k:04d}',src,k,False,registry)
                    for k in CHECKS+EXTENDED if k<=args.limit}
        if args.limit >= 512:
            v['early'] = evaluation(f'main_{src}_0032',src,32,True,registry)
            v['main'] = evaluation(f'main_{src}',src,512,True,registry)
            print(src,v['main'])
            for k in (1000,1280):
                if k <= args.limit:
                    v[f'main_{k}'] = evaluation(f'main_{src}_{k}',src,k,True,registry)
                    print(src,k,v[f'main_{k}'])
        print(src,'development ms',[(k,round(t['mean_s']*1000,2),t['severe']) for k,t in v['dev'].items()])
    all_seeds = sum(scenes.values(),[]) + list(DEV) + list(MAIN) + [181701,181702,181703]
    expect(len(set(all_seeds))==len(all_seeds),'leakage across training and test scenes')
    results['input_signatures'] = registry
    suffix = f'{args.limit:04d}_'+'_'.join(args.sources)
    out = BASE/f'audit_{suffix}.json'
    out.write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
    for prefix in ('G','L'):
        srcs = [s for s in args.sources if s[0]==prefix]
        if not srcs:
            continue
        runs = {s:chart.training(s)[:args.limit] for s in srcs}
        dev = {s:{k:r['mean_s'] for k,r in results[s]['dev'].items()} for s in srcs}
        image = chart.render(runs,dev,{k:(12,registry[k]) for k in DEV},
                             experiment='REBUILD181B', detail='统一评估温度 0.2。')
        image.save(BASE/f'reward_{prefix}_{suffix}.png',dpi=(180,180))


if __name__=='__main__':
    main()
