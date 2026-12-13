"""Summarize paired Windows resource receipts. Only use trusted local checkpoints."""
import argparse
from collections import Counter
import csv
import ctypes as C
import json
import math
from pathlib import Path
from statistics import median
import struct

from .compare_resume import complete_run, compare_checkpoints, run
from .profile_stability import ORDER, REFERENCE, STEPS
from simulation.native.paths import RESULTS

MIB = 1024**2


def cpu_classes():
    # Query by logical index in processor group zero on the test laptop.
    lib = C.WinDLL('kernel32',use_last_error=True)
    size = C.c_uint32()
    lib.GetSystemCpuSetInformation(None,0,C.byref(size),None,0)
    data = C.create_string_buffer(size.value)
    if not lib.GetSystemCpuSetInformation(data,size,C.byref(size),None,0):
        raise C.WinError(C.get_last_error())
    classes = {}
    i = 0
    while i<size.value:
        length,kind,_,group,lp,_,_,_,eff = struct.unpack_from('<IIIHBBBBB',data,i)
        if length<19:
            raise ValueError('Invalid Windows CPU set')
        if kind==0 and group==0:
            classes[lp]=eff
        i+=length
    return classes


def dist(values):
    x=sorted(values)
    return dict(n=len(x),minimum=x[0],median=median(x),
                p95=x[math.ceil(.95*len(x))-1],maximum=x[-1])


def write_csv(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def signals(rows):
    # Exclude all measured host metrics. Keep every simulated identity field.
    fields = {
        'chunk':'gs until active heap dispatch network_calls events stale decisions completed timeouts nonfinal_count final_count',
        'traffic':'gs requests sha256',
        'period':'gs replay samples sample_hash',
        'end':'gs',
    }
    fields['tail']=fields['chunk']
    return [(r['kind'],*(r[k] for k in fields[r['kind']].split())) for r in rows]


def read_arm(path,label):
    seed=int(label[:2])
    result=complete_run(path,seed)
    rows=[json.loads(s) for s in (path/'metrics.jsonl').read_text().splitlines()]
    assert [r['kind'] for r in rows]==(['traffic']+['chunk']*24+['period'])*STEPS+['traffic','tail','end']
    assert result['gs']==STEPS and result['final_physics_verify']['code']==0
    with (path/f'seed{seed}_engineering.csv').open(newline='') as f:
        engine=list(csv.DictReader(f))
    with (path/f'seed{seed}_raw.csv').open(newline='') as f:
        raw=list(csv.DictReader(f))
    chunks=[]
    periods=[]
    events=0
    for i in range(STEPS):
        packet=rows[i*26:(i+1)*26]
        traffic,part,gs=packet[0],packet[1:-1],packet[-1]
        assert all(r['gs']==i+1 for r in packet)
        assert [r['until'] for r in part]==[i*7200+j*300 for j in range(1,25)]
        assert int(raw[i]['arrived'])==traffic['requests']==int(engine[i]['arrivals'])
        assert gs['replay']==min(32768,4096*(i+1)) and gs['samples']==4096
        assert ('save' in gs)==(i+1 in (8,STEPS))
        assert int(engine[i]['queued_arrival_records'])==0
        for r in part:
            assert r['decisions']==r['final_count']+r['nonfinal_count']>0
            assert 0<r['inference_s']<=r['pick_s']<=r['wall']
            r.update(label=label,us=r['wall']*1e6/r['decisions'],
                     cpu_pct=100*r['cpu']/r['wall'],forward_us=r['inference_s']*1e6/r['network_calls'])
        chunks.extend(part)
        def total(k):
            return sum(r[k] for r in part)
        events+=total('events')
        assert events==int(engine[i]['events'])
        assert part[-1]['active']==int(engine[i]['active_requests'])
        assert total('wall')+gs.get('save',0)<=gs['wall']
        periods.append(dict(label=label,gs=i+1,requests=traffic['requests'],events=total('events'),
            decisions=total('decisions'),calls=total('network_calls'),action=raw[i]['action'],
            reward=float(raw[i]['reward_raw']),e2e_ms=float(raw[i]['e2e_penalized_ms']),
            timeouts=int(raw[i]['timed_out']),elapsed=gs['wall'],advance=total('wall'),
            generate=gs['generate'],inject=gs['inject'],fingerprint=gs['fingerprint'],
            learn=gs['learn'],save=gs.get('save',0),save_bytes=gs.get('save_bytes',0),
            us=total('wall')*1e6/total('decisions'),forward=total('inference_s'),
            forward_us=total('inference_s')*1e6/total('network_calls'),
            features=total('pick_s')-total('inference_s'),physical=total('wall')-total('pick_s'),
            cpu_pct=100*gs['cpu']/gs['wall'],advance_cpu_pct=100*total('cpu')/total('wall'),
            host_busy_pct=100*gs['host_busy'],cycles_per_dispatch=total('cycles')/total('decisions'),
            replay=gs['replay'],ws=gs['ws']/MIB,private=gs['private']/MIB,peak_ws=gs['peak_ws']/MIB,
            active=part[-1]['active'],max_sample_active=max(r['active'] for r in part),
            heap=part[-1]['heap'],dispatch=part[-1]['dispatch'],traffic=traffic['sha256']))
    assert rows[-2]['until']==STEPS*7200+1.50001
    end=rows[-1]
    assert abs(sum(r['elapsed'] for r in periods)+end['finalize']-end['wall'])<1.
    summary=dict(total=end['wall'],cpu_pct=100*end['cpu']/end['wall'],finalize=end['finalize'],
                 peak_ws=end['peak_ws']/MIB,private_end=end['private']/MIB,requests=result['requests'],
                 timeouts=result['timeouts'],S=result['S_steps'],D=result['D_steps'],T=result['T_steps'],
                 elapsed=dist(r['elapsed'] for r in periods),advance=dist(r['advance'] for r in periods),
                 private_9_12=[r['private'] for r in periods[8:]],ws_9_12=[r['ws'] for r in periods[8:]])
    return rows,periods,chunks,summary


def classify(rows):
    limit=1.5*median(r['us'] for r in rows)
    for r in rows:
        r['limit_us']=limit
        r['slow']=int(r['us']>limit)
    slow=[r for r in rows if r['slow']]
    worst=max(rows,key=lambda r:r['us'])
    return dict(limit=limit,slow=len(slow),us=dist(r['us'] for r in rows),
                worst=[worst['label'],worst['gs'],worst.get('until')])

def analyze(root,output):
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled')
    output.mkdir(exist_ok=False,parents=True)
    classes=cpu_classes()
    frames={}
    for label in ORDER:
        frames[label]=read_arm(root/label,label)
    prior=json.loads((REFERENCE/'timing.jsonl').read_text().splitlines()[-1])
    records=dict(classes=classes,arms={},seeds={})
    periods=[]
    chunks=[]
    for label,(rows,windows,parts,summary) in frames.items():
        for part in parts:
            part['class0']=classes[part['core0']]
            part['class1']=classes[part['core1']]
        if label.startswith('13'):
            assert [w['traffic'] for w in windows[:3]]==prior['traffic'][:3]
            assert [w['dispatch'] for w in windows[:3]]==[b['dispatch_hash64'] for b in prior['boundaries']]
        records['arms'][label]=summary
        periods.extend(windows)
        chunks.extend(parts)
    for seed in (13,14):
        tags=[str(seed)+s for s in 'ab']
        first,second=[frames[t] for t in tags]
        assert signals(first[0])==signals(second[0]),f'{seed} trace mismatch'
        a,b=[root/t for t in tags]
        item=dict(ledger=run(a,b,seed),signals_equal=True,checkpoints=compare_checkpoints(a,b,seed))
        for kind,i in [('period',1),('chunk',2)]:
            l,r=first[i],second[i]
            info=classify(l+r)
            info['paired_slow']=sum(x['slow'] and y['slow'] for x,y in zip(l,r,strict=True))
            for x,y in zip(l,r,strict=True):
                x['pair_us']=y['us']
                y['pair_us']=x['us']
            info['paired_ratio']=dist(max(x['us'],y['us'])/min(x['us'],y['us']) for x,y in zip(l,r))
            item[kind]=info
        records['seeds'][seed]=item
    records['total']={k:sum(w[k] for w in periods) for k in (
        'requests','timeouts','events','calls','decisions','advance','generate','fingerprint',
        'inject','forward','features','physical','save','learn','save_bytes')}
    records['total']['wall']=sum(s['total'] for s in records['arms'].values())
    records['total']['cpu_pct']=sum(s['cpu_pct']*s['total'] for s in records['arms'].values())/records['total']['wall']
    records['diagnostics']={k:dist(r[k] for r in periods) for k in (
        'us','advance','elapsed','forward_us','max_sample_active','host_busy_pct','advance_cpu_pct')}
    records['diagnostics']['save']=dist(r['save'] for r in periods if r['save'])
    records['diagnostics']['ordinary']=dist(r['elapsed'] for r in periods if not r['save'] and r['gs']!=1)
    records['slow_classes']=dict(Counter(f"{r['class0']}->{r['class1']}" for r in chunks if r['slow']))
    records['all_classes']=dict(Counter(f"{r['class0']}->{r['class1']}" for r in chunks))
    write_csv(output/'periods.csv',periods)
    write_csv(output/'chunks.csv',chunks)
    (output/'summary.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records['total'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,help='Trusted local diagnostic directory with learner checkpoints')
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    if not args.output.resolve().is_relative_to(RESULTS.resolve()):
        ap.error('Use a new directory under runs/results')
    analyze(args.root,args.output)
