"""Reconstruct exogenous intensity and compare with factual 336 GS ledgers."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .probe import BASE,OUT,run_dir,sim,H,DirectMatrix39


def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1])


def inspect(seed, output):
    root=run_dir(seed)
    def read(kind):
        with (BASE/'formal336_seed13_14'/f'seed{seed}_{kind}.csv').open() as f:
            return list(csv.DictReader(f))
    raw=read('raw')
    eng=read('engineering')
    demand=sim.FormalDemand(sim.make_plan(seed,training_steps=336),seed)
    assert demand.plan.identity==json.loads((root/f'seed{seed}_summary.json').read_text())['userplan_identity']
    pkg=torch.load(root/f'seed{seed}_evaluation.pt',map_location='cpu',weights_only=False)
    nets=[DirectMatrix39(),DirectMatrix39()]
    for net,k in zip(nets,['early_D','late_D']):
        net.load_state_dict(pkg[k])
    bias=nets[0].cell_bias.detach().numpy()
    bias_only=sim.decode_scores_original(bias)
    empty=np.zeros((28,32),bool)
    data=[]
    first=[]
    for i,(x,y) in enumerate(zip(raw,eng,strict=True)):
        assert int(x['gs'])==i and int(x['arrived'])==int(y['arrivals'])
        audit=demand.audit()
        assert int(y['active_users'])==audit['active_users']
        features=sim.placement_features(empty,demand)
        layouts=[sim.decode_scores_original(net(features).detach().numpy()) for net in nets]
        if i==0:
            first=layouts
            assert np.array_equal(first[0],pkg['early_layout'])
        data.append(dict(**x,active_users=audit['active_users'],expected=audit['actual_expected_requests'],
                         regime=demand.regime_id,region=demand.hot_region,service=demand.hot_service,
                         daily=demand.daily_factor,initial_diff=int((layouts[0]!=first[0]).sum()),
                         trained_diff=int((layouts[1]!=first[1]).sum()),
                         init_to_trained=int((layouts[1]!=layouts[0]).sum()),
                         early_replicas=int(layouts[0].sum()),late_replicas=int(layouts[1].sum())))
        demand.advance()
    with (output/f'seed{seed}.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    def col(k):
        return np.array([float(q[k]) for q in data])
    reward=col('reward_raw')
    ms=col('e2e_penalized_ms')
    arrivals=col('arrived')
    ex=col('expected')
    fee=-reward-.01*ms
    jump=np.diff(reward)
    keep=np.array([r['action']=='KEEP' for r in raw[1:]])
    regime=np.diff(col('regime'))!=0
    hotspot=(np.diff(col('service'))!=0)|(np.diff(col('region'))!=0)
    def span(x):
        return list(map(float,[min(x),np.median(x),max(x)]))
    def group(mask):
        if not mask.any():
            return None
        return dict(n=int(mask.sum()),mean_abs=float(abs(jump[mask]).mean()),
                    max_abs=float(abs(jump[mask]).max()))
    def detail(i):
        return [int(i+1),raw[i+1]['action'],int(arrivals[i]),int(arrivals[i+1]),
                round(ms[i],3),round(ms[i+1],3),round(jump[i],5),
                bool(regime[i]),bool(hotspot[i]),round(fee[i+1]-fee[i],6)]
    print(json.dumps(dict(seed=seed,bias_flips=int((first[0]!=bias_only).sum()),
        init_replicas=int(first[0].sum()),init_per_stage=span(first[0].sum(1)),
        init_diff=span(col('initial_diff')),trained_diff=span(col('trained_diff')),
        trained_copies=span(col('late_replicas')),init_to_trained=span(col('init_to_trained')),
        corr_expected_arrivals=correlation(ex,arrivals),corr_expected_reward=correlation(ex,reward),
        corr_diff_expected_reward=correlation(np.diff(ex),jump),
        corr_keep_diff=correlation(np.diff(ex)[keep],jump[keep]),
        abs_fee_vs_reward=float(abs(np.diff(fee)).sum()/abs(jump).sum()),
        arrivals=span(arrivals),keep=group(keep),redeploy=group(~keep),load_switch=group(regime),
        hot_only=group(hotspot&~regime),ordinary=group(~(regime|hotspot)),
        windows=[[a,b,round(reward[a:b].mean(),4),round(ms[a:b].mean(),3)] for a,b in
                 [(0,8),(8,32),(32,168),(168,336)]],
        largest=[detail(i) for i in np.argsort(-abs(jump))[:5]],
        largest_keep=detail(int(np.argmax(abs(jump)*keep))),
        resume=detail(167)),default=float),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    output=parser.parse_args().output
    output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    with torch.no_grad():
        for seed in [13,14]:
            inspect(seed,output)
