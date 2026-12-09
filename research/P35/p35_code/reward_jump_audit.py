"""Audit natural exogenous jumps vs discontinuities in frozen native Reward.
Raw Reward is not normalized, smoothed or changed. Differences from same-case
paired arms are additional *diagnostics only*. Independent windows/trajectories
are never stitched into a single training curve.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

def load(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def analyze(root,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    result={}
    for seed in (13,17):
        arms={k:load(Path(root)/f'continuous_s{seed}_{k}/windows.csv') for k in ('D0','P33','P34','static224')}
        n=168
        assert all(len(v)==n for v in arms.values())
        requests=np.array([int(r['requests']) for r in arms['D0']])
        base_request_keys=[(r['trace_sha256'],r['external_sha256']) for r in arms['D0']]
        for k,rows in arms.items():
            assert base_request_keys==[(r['trace_sha256'],r['external_sha256']) for r in rows],k
            assert [int(r['period']) for r in rows]==list(range(1,169))
            assert sum(r['action'] not in ('BOOTSTRAP','KEEP') for r in rows)==0
        rewards={k:np.array([float(r['reward_raw']) for r in rows]) for k,rows in arms.items()}
        increments={k:np.diff(v) for k,v in rewards.items()}
        step_corr={f'{a}_vs_{b}':float(np.corrcoef(increments[a],increments[b])[0,1]) for a,b in [('D0','P33'),('D0','P34'),('D0','static224')]}
        gaps={k:rewards[k]-rewards['D0'] for k in ('P33','P34','static224')}
        top=np.argsort(abs(increments['D0']))[::-1][:8]
        details=[]
        for i in top:
            details.append(dict(period=int(i+2),reward_jump_D0=float(increments['D0'][i]),
                reward_jump_P33=float(increments['P33'][i]),reward_jump_P34=float(increments['P34'][i]),
                request_jump=int(requests[i+1]-requests[i]),
                requests_prev=int(requests[i]),requests_new=int(requests[i+1]),
                delta_gap_P34_vs_D0=float(gaps['P34'][i+1]-gaps['P34'][i])))
        result[str(seed)]=dict(all_arms_matched_requests=True,has_no_post_bootstrap_redeploy=True,
            raw_d0_reward_max_abs_step_jump=float(np.max(abs(increments['D0']))),
            raw_d0_reward_median_abs_step_jump=float(np.median(abs(increments['D0']))),
            reward_step_jump_correlations=step_corr,
            raw_d0_requests_corr=float(np.corrcoef(rewards['D0'],requests)[0,1]),
            difference_reward_std={k:float(np.std(v)) for k,v in gaps.items()},
            difference_reward_mean={k:float(np.mean(v)) for k,v in gaps.items()},
            biggest_abs_reward_jumps=details)
        try:
            import matplotlib.pyplot as plt
            xs=np.arange(1,n+1)
            fig,ax=plt.subplots(figsize=(11,5))
            for k in ('D0','P33','P34','static224'):ax.plot(xs,rewards[k],lw=.9,alpha=.85,label=k)
            ax.set(xlabel='Native physical window, H1013 (NOT training GS)',ylabel='Raw native per-window Reward',title=f'Seed {seed}: exact unsmoothed physical Reward, matched requests')
            ax.legend();fig.tight_layout();fig.savefig(out/f'raw_reward_seed{seed}.png',dpi=145);plt.close(fig)
            fig,ax=plt.subplots(figsize=(11,4))
            for k in ('P33','P34','static224'):ax.plot(xs,gaps[k],lw=1.,label=f'{k}-D0')
            ax.axhline(0,c='black',lw=.7);ax.set(xlabel='Matched H1013 physical window (NOT training GS)',ylabel='Native Reward difference vs D0',title=f'Seed {seed}: matched physical Reward differences (unsmoothed)')
            ax.legend();fig.tight_layout();fig.savefig(out/f'reward_differences_seed{seed}.png',dpi=145);plt.close(fig)
        except Exception as exc:result[str(seed)]['figure_error']=str(exc)
    (out/'jump_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    for seed,v in result.items():
        print('JUMP_AUDIT',seed,'corr',v['reward_step_jump_correlations'],'maxraw',v['raw_d0_reward_max_abs_step_jump'],'mean_diff_p34',v['difference_reward_mean']['P34'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();analyze(a.root,a.out)
