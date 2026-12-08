"""Verify the frozen cold-search grid and plot its unsmoothed three checkpoint measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def report(root):
    result=json.loads((root/'summary.json').read_text())
    data=result['frozen']
    seeds,cases=(20261113,20261117),(923,924)
    grid={(r['seed'],r['case'],r['gs']):r for r in data}
    assert len(grid)==12 and result['identities_verified']
    training=[]
    layout=json.loads((root/'layout.json').read_text())['matrix']
    for seed in seeds:
        theta=np.zeros(14)
        directions_measured=0
        for i in range(8):
            d=root/'train'/str(seed)/str(i)
            u=json.loads((d/'update.json').read_text())
            native=json.loads((d/'main.json').read_text())
            assert np.allclose(native['identity']['theta'],theta,rtol=1e-12,atol=1e-12)
            arrivals=[(t['external_sha256'],t['trace_sha256'],t['requests']) for t in native['windows']]
            assert len(arrivals)==8
            estimates=[]
            for k,pair in enumerate(u['directions']):
                direction=np.array(pair['direction'])
                arms=[]
                for sign,name in ((1,'plus'),(-1,'minus')):
                    r=json.loads((d/f'{name}{k}.json').read_text())
                    assert r['identity']['matrix']==layout and r['identity']['tau']==.5
                    assert np.allclose(r['identity']['theta'],theta+sign*.07*direction,rtol=1e-12,atol=1e-12)
                    assert r['trace']==native['trace']
                    assert [(t['external_sha256'],t['trace_sha256'],t['requests']) for t in r['windows']]==arrivals
                    arms.append(float(np.mean([t['reward_raw'] for t in r['windows']])))
                diff=arms[0]-arms[1]
                assert abs(diff-pair['difference'])<1e-10
                estimates.append(direction*diff/.14)
                directions_measured+=1
            grad=np.mean(estimates,axis=0)
            theta=theta+.15*grad/max(1.,np.linalg.norm(grad))
            assert np.allclose(theta,u['theta_after'],rtol=1e-10,atol=1e-10)
        assert np.allclose(theta,json.loads((root/'weights'/str(seed)/'64.json').read_text())['theta'],
                           rtol=1e-10,atol=1e-10)
        training.append(dict(seed=seed,main_GS=64,additional_branch_windows=256,updates=8,
                             paired_directions=directions_measured,zero_to_64_parameter_l2=float(np.linalg.norm(theta))))
    (root/'training_verification.json').write_text(json.dumps(training,indent=2,allow_nan=False)+'\n')
    by_case=[]
    shares=[]
    for case in cases:
        for seed in seeds:
            for start,end in ((0,32),(32,64),(0,64)):
                a=grid[seed,case,start]
                b=grid[seed,case,end]
                assert a['trace']==b['trace'] and a['requests']==b['requests'] and a['physical_fee']==b['physical_fee']
                by_case.append(dict(case=case,seed=seed,from_GS=start,to_GS=end, reward_delta=b['reward']-a['reward'],
                                    penalized_mean_ms_delta=b['penalized_mean_ms']-a['penalized_mean_ms'],
                                    p99_ms_delta=b['p99_ms']-a['p99_ms'], fee_delta=b['physical_fee']-a['physical_fee'],
                                    censored_delta=b['censored']-a['censored']))
            initial,middle,last=(grid[seed,case,g] for g in (0,32,64))
            total=last['reward']-initial['reward']
            shares.append(dict(seed=seed,case=case,raw_gain_0_to_32=middle['reward']-initial['reward'],
                               raw_gain_32_to_64=last['reward']-middle['reward'],raw_gain_0_to_64=total,
                               fraction_of_positive_0_to_64_gain_by_32=(middle['reward']-initial['reward'])/total
                               if total>0 else None))
    (root/'phase_shares.json').write_text(json.dumps(shares,indent=2,allow_nan=False)+'\n')
    with (root/'frozen_changes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,by_case[0]);w.writeheader();w.writerows(by_case)
    font=next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith('Noto Sans CJK')),None)
    if font:
        plt.rcParams['font.family']=font
    fig,axes=plt.subplots(2,2,figsize=(8.8,5.7),sharex=True)
    palette=('#275983','#b95324')
    for j,case in enumerate(cases):
        for k,seed in enumerate(seeds):
            records=[grid[seed,case,gs] for gs in (0,32,64)]
            for i,key in enumerate(('reward','penalized_mean_ms')):
                ax=axes[i,j]
                ax.plot((0,32,64),[r[key] for r in records],marker='o',linewidth=1.8,
                        markersize=4.2,color=palette[k],label=str(seed))
                ax.grid(axis='y',color='#dddddd',linewidth=.6)
                ax.spines[['top','right']].set_visible(False)
                ax.set_xticks([0,32,64])
        axes[0,j].set_title(f'历史需求 {case}' if font else f'Historical demand {case}',fontsize=12)
        axes[1,j].set_xlabel('主训练窗 GS' if font else 'Main training windows (GS)')
    axes[0,0].set_ylabel('平均原始 Reward' if font else 'Mean raw reward')
    axes[1,0].set_ylabel('惩罚时延 (ms)' if font else 'Penalized delay (ms)')
    label='固定部署与温度的冷启动策略搜索' if font else 'Cold-start policy search at a fixed placement and temperature'
    fig.suptitle(label,fontsize=15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.95))
    fig.savefig(root/'cold_search_curve.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    report(p.parse_args().root)
