"""Read the original REBUILD177 trajectories, without constructing a simulator."""
import argparse
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"runs"/"results"/"REBUILD177"


def errors(truth, prediction):
    a, b = np.asarray(truth), np.asarray(prediction)
    ea, eb = np.abs(a-b), np.abs(a)
    return dict(n=len(a),mae=float(ea.mean()), zero_mae=float(eb.mean()),
                ratio=float(ea.sum()/eb.sum()) if eb.sum() else None,
                hits=int(((a*b)>0).sum()), ties=int(((a*b)==0).sum()),
                median_error=float(np.median(ea)), truth_mean=float(a.mean()),
                pred_mean=float(b.mean()))


def block(rows, folder):
    data = {}
    metrics = {k: [] for k in ['total','cpu','wire','value','long']}
    sums = dict(credit_norm=0., real_norm=0., control_norm=0., arrival=0, tail=0.,
                request_seconds=0., ordinary_seconds=0., physical=0, paired_up=0,
                pairs=0, terminal_pending=0, biggest_backlog=0, observations=0,
                over=0, over_pred=0, over_hits=0)
    for row in rows:
        with np.load(folder/row['trace']) as t:
            arrivals = t['y_arrived']
            lanes = np.flatnonzero(t['y_done'])
            assert len(lanes)==2 and np.array_equal(arrivals[lanes],t['y_completed'][lanes])
            assert np.all(t['y_pending'][lanes]==0)
            assert np.isclose(t['y_cost'].sum(),t['y_delay'][lanes].sum())
            assert np.array_equal(t['path_x'][:,0].any(2), np.ones((len(arrivals),22)))
            assert np.all(t['path_x'][:,0].transpose(0,2,1)@t['s_stages'][:,:,6:8]
                          <=t['s_nodes'][:,:,1:])
            actual, pred = t['y_boundary_dwell'], t['pred'].astype(float)
            v, q = t['return'],t['value']
            j = lanes[0]+1
            for k in ['history','carry','previous','nodes','stages','links','valid']:
                a=t['s_'+k]
                assert np.array_equal(a[0],a[j]),k
            for name, ix in [('total',slice(None)),('cpu',slice(0,704)),('wire',slice(704,2992))]:
                metrics[name].append([float((a[0,ix]-a[j,ix]).sum()) for a in [actual,pred]])
            metrics['value'].extend(np.stack([v,q],-1).tolist())
            metrics['long'].append([v[0]-v[j],t['m'][0,0]-t['m'][j,0]])
            pending=t['y_boundary_pending']
            sums['terminal_pending'] += int(pending[lanes].sum())
            sums['biggest_backlog'] = max(sums['biggest_backlog'],int(pending.max()))
            sums['arrival'] += int(arrivals[lanes].sum())
            sums['tail'] += float(t['y_tail'].sum())
            sums['request_seconds'] += float(t['y_cost'].sum())
            sums['ordinary_seconds'] += float(actual.sum())
            sums['physical']+=len(v)
            sums['paired_up']+=row['paired_up']
            sums['pairs']+=row['paired_choices']
            co, adv = t['co'], t['adv']
            sums['credit_norm']+=float((co**2).sum())
            sums['real_norm']+=float(32*(adv**2).sum())
            tmp=co.copy()
            tmp[:,0]-=adv[:,None]
            sums['control_norm']+=float((tmp**2).sum())
            # Work at current-frame per-request sizes, no inherited work or cutoff.
            for key in ('y_od','od'):
                c=t[key].sum(2)*t['s_stages'][:,:,3,None]
                ratios=c.sum(1)/t['s_nodes'][:,:,0]/7200
                if key=='y_od':
                    obs=ratios>1.
                else:
                    estimated=ratios>1.
            sums['observations']+=int(obs.size)
            sums['over']+=int(obs.sum())
            sums['over_pred']+=int(estimated.sum())
            sums['over_hits']+=int((obs&estimated).sum())
    data.update(sums,delay_s=sums['request_seconds']/sums['arrival'],
                lower=int(rows[0]['step']),upper=int(rows[-1]['step']),
                max_replay=max(r['replay'] for r in rows),
                largest_mean_kl=max(r['joint_kl'] for r in rows))
    for key in ['seconds','tv','joint_kl','alpha','paired_logodds','replicas','entropy','delta_l2']:
        data[key]=float(np.mean([r[key] for r in rows if r[key] is not None]))
    for key,arr in metrics.items():
        data[key]=errors(*np.array(arr).T)
    return data


def parse(folder, upto):
    rows=[json.loads(line) for line in (folder/'updates.jsonl').read_text('utf8').splitlines()]
    rows=rows[:upto]
    if not rows or [r['step'] for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError('training steps missing')
    return rows


def combine_frozen(source, first, second):
    from training.frozen177 import summarize
    def read(folder, name):
        return json.loads((folder/name).read_text('utf8'))
    a,b=read(first,'run.json'),read(second,'run.json')
    for key in ('source','seeds','periods','seed_formula','native','step'):
        if a[key]!=b[key]:
            raise ValueError('unmatched '+key)
    if a['source']!=source.name:
        raise ValueError('wrong training run')
    import hashlib
    for run, variant in [(a,'initial'),(b,'trained')]:
        detail=run['checkpoints'][variant]
        if hashlib.sha256((source/detail['file']).read_bytes()).hexdigest()!=detail['sha256']:
            raise ValueError("wrong weights")
    return summarize(read(first,'summary.json')['episodes']+read(second,'summary.json')['episodes'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--upto',type=int)
    p.add_argument('--group',type=int,default=16)
    p.add_argument('--frozen',nargs=2)
    a=p.parse_args()
    source=ROOT/a.run
    if source.resolve().parent!=ROOT.resolve() or a.group<1:
        p.error("bad source or group")
    rows=parse(source,a.upto)
    result=dict(all=block(rows,source),elapsed=rows[-1]['elapsed'],
                blocks=[block(rows[k:k+a.group],source) for k in range(0,len(rows),a.group)])
    if a.frozen:
        result['eval']=combine_frozen(source,*[ROOT/s for s in a.frozen])
    name=f"diagnosis_{len(rows):04d}_{a.group}"+('_paired' if a.frozen else '')+'.json'
    (source/name).write_text(json.dumps(result,allow_nan=False,indent=2),'utf8')
    print(json.dumps(result['all'],allow_nan=False))


if __name__=='__main__':
    main()
