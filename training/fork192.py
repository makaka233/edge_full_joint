"""Frozen same-world diagnostic. A branch never enters training."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import World, OUT, STEP
from training.agent192 import sample, estimate
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get

CASES = [(37, 135, 6, 9), (39, 271, 12, 20), (40, 225, 18, 15), (42, 195, 12, 31)]
SOURCE = OUT/"h3_dev_36_512"
LABEL = "h3_duration-512-base"


def probability(tr, net, stage):
    """Conditional probabilities on visited prefixes, not path interventions."""
    n = tr.x.shape[1]
    sel = slice(stage*n, (stage+1)*n)
    b, c = (v.numpy() for v in net(tr.z))
    pos = np.where(tr.ids//n == stage)[0]
    k = pos[0]
    part = tr.dynamic*c
    raw = b + part.sum(-1)
    def p(z):
        v = np.where(tr.mask, z, -np.inf)
        e = np.exp(v-v.max(1, keepdims=True))
        return e/e.sum(1, keepdims=True)
    all_p = p(raw)
    row = all_p[:, sel].sum(1)
    active = tr.mask[:, sel].sum(1)
    avail = np.flatnonzero((np.arange(len(row)) > k) & (active>0))
    cpu = part[:, :, [3,5,7,9]].sum(-1)
    wire = part[:, :, [4,6,8,10]].sum(-1)
    report = dict(first=int(k), after_first=len(avail), stop=all_p[-1,-1],
                  choices_at_stop=int(tr.mask[-1].sum()), sites_at_stop=int(active[-1]),
                  mass_sum=row[avail].sum(), row_mass_at_stop=row[-1],
                  logp=tr.logp.sum(), count=len(pos), sequence=tr.ids)
    path = dict(prefix_sites=active, p_row=row, p_stop=all_p[:,-1],
                p_no_cpu=p(raw-cpu)[:,sel].sum(1), p_no_wire=p(raw-wire)[:,sel].sum(1),
                p_no_static=p(raw-np.r_[b[:-1],0.])[:,sel].sum(1),
                p_no_counts=p(raw-part[:,:,:3].sum(-1))[:,sel].sum(1))
    for name, values in path.items():
        if name.startswith("p_no_"):
            report[name+'_sum'] = values[avail].sum()
    return report, path


@torch.no_grad()
def one(case, model, folder):
    ix, t, stage, node = case
    actor, fore, resp, factor, _ = model
    if factor:raise ValueError('unexpected factor')
    start_frame, end = STEP*t, STEP*(t+1)
    s = provision(draw('dev',ix))
    with np.load(SOURCE/f"{ix}_{LABEL}_0.npz", allow_pickle=False) as a, World(
            s, 336*STEP, management=config(s,100.)) as w:
        frames = a['frames']
        if np.where(frames[:,4]>10000)[0][0]//STEP != t:raise ValueError('index')
        x = a['x']
        for action in x[:t]:
            w.advance(action)
        np.testing.assert_array_equal(w.out[:start_frame],frames[:start_frame])
        np.testing.assert_array_equal(w.history[:start_frame],a['history'][:start_frame])
        rate = estimate(fore,w.history[:start_frame]).double().numpy()
        np.testing.assert_array_equal(rate,a['rates'][t])
        counts = a['count']
        sl = slice(counts[:t].sum(), counts[:t+1].sum())
        ref = a['history'][start_frame:end]
        all_rows = []
        before = sum(i.sum() for i in w.exposure)
        for arm in range(65):
            seed = key('dev',ix,'eval') if arm==0 else key('audit',ix,('fork512',arm))
            rng = np.random.default_rng(key('dev',ix,('actor',seed,0,t)))
            tr = sample(w,actor,resp,rate,rng)
            if arm==0:
                for k,v in (('paths',tr.ids),('logp',tr.logp)):
                    np.testing.assert_array_equal(v,a[k][sl])
                np.testing.assert_array_equal(tr.x,x[t])
                np.testing.assert_array_equal(tr.load,a['load'][t])
                with w.branch() as c:
                    c.advance(tr.x)
                    np.testing.assert_array_equal(c.out[:end],frames[:end])
            info, probs = probability(tr,actor,stage)
            with w.branch(end) as c:
                c.advance(tr.x)
                row = c.summary()
                np.testing.assert_array_equal(c.history[start_frame:end],ref)
                d = c.exposure[-1]
                np.testing.assert_allclose(before+d.sum(),row['total'],rtol=1e-8)
                frame = c.out[start_frame:end]
                if arm==0:np.testing.assert_array_equal(frame[:,4],frames[start_frame:end,4])
                area = d.sum()
                info.update(arm=arm, seed=seed, hash=row['hash'], requests=int(ref.sum()),
                            delay=area/ref.sum(),area=area, backlog=int(frame[:,4].max()),
                            drain_s=row['elapsed_physical']-900*end, total_copies=int(tr.x.sum()),
                            cpu_area=d[:s.n].sum(),wire_area=d[s.n:s.n+s.edges].sum(),
                            cpu_load=tr.load[:s.n].max(), node_load=tr.load[node],
                            stage_node=int(tr.x[stage,node]))
                np.savez_compressed(folder/f"{ix}_{arm}.npz",x=tr.x,logp=tr.logp,
                       ids=tr.ids, load=tr.load,frames=frame,exposure=d, rates=rate,
                       history=c.history[start_frame:end],**probs)
                all_rows.append(info)
        if len({a['hash'] for a in all_rows})!=1:raise ValueError('exogenous mismatch')
        write(folder/f'{ix}.json',dict(case=case, prior_area=before,rows=all_rows))
        variants = all_rows[1:]
        result=dict(case=case,original=all_rows[0],single=sum(r['count']==1 for r in variants),
                    severe=sum(r['backlog']>10000 for r in variants),
                    delays=np.quantile([r['delay'] for r in variants],[0,.1,.5,.9,1]),
                    mean=np.mean([r['delay'] for r in variants]))
        print(ix, result['single'],result['severe'],result['delays'],flush=True)
        return result


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model=get('h3_duration',512,'base',snapshot=True)
    if model[-1]!=json.loads((SOURCE/'sources.json').read_bytes())[LABEL]:raise ValueError('weights')
    folder=start(args)
    if json.loads((folder/'run.json').read_bytes())['dll']!=json.loads((SOURCE/'run.json').read_bytes())['dll']:
        raise ValueError('kernel')
    begin=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows=list(ex.map(lambda x:one(x,model,folder),CASES))
    write(folder/'summary.json',dict(weight=model[-1],wall=time.perf_counter()-begin,results=rows))
