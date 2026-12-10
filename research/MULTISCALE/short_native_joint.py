"""Real original D/S/12D-Gate optimizer smoke, not new 74D T or 7200s acceptance."""
import argparse
from dataclasses import field, make_dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def freeze_digest(parameters):
    return hashlib.sha256(b''.join(
        p.detach().cpu().numpy().tobytes() for p in parameters)).hexdigest()


def weighted_metrics(rows):
    completed=[v for row in rows for v in row.get('completed_delays',[])]
    penalized=[v for row in rows for v in row.get('penalized_delays',[])]
    return dict(count=len(penalized),completed=len(completed),
        censored=len(penalized)-len(completed),
        completed_e2e_ms=1000*float(np.mean(completed)) if completed else None,
        penalized_e2e_ms=1000*float(np.mean(penalized)) if penalized else None,
        penalized_p99_ms=1000*float(np.quantile(penalized,.99)) if penalized else None,
        mean_raw_reward=float(np.mean([r['reward_raw'] for r in rows])))


def run_seed(seed,*,episodes=2,updates_s_per_gs=2):
    from edge_joint import adaptive_training as at
    from edge_joint import inventory_joint as inv
    from research.D_LEARNED.policy import DirectMatrixPolicy
    from edge_d.world import stable_seed
    torch.set_num_threads(1)
    Config=make_dataclass('MultiscaleDirectSmokeConfig',
        [('d_actor',str,field(default='direct-matrix'))],
        bases=(at.Config,),frozen=True)
    cfg=Config(seed=seed,periods=8,s_batch=32,
        s_updates_per_gs=updates_s_per_gs,
        s_update_timing='period',macro_mode='learned')
    _old_d,s,_old_opt,replay,gate,gate_opt=at.components(cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(stable_seed('MULTISCALE-native-D',seed)))
        d=DirectMatrixPolicy()
    dopt=torch.optim.Adam(d.parameters(),lr=cfg.d_lr)
    start_d,start_t=freeze_digest(d.parameters()),freeze_digest(gate.parameters())
    def frozen_eval(tag):
        scene=int(stable_seed('MULTISCALE-frozen-eval',seed))
        env=inv.world(cfg,scene,'fixed')
        before_actions=s.actions
        try:
            with torch.no_grad():
                rows,_,_=at.episode(cfg,env,d,s,gate,scene,'fixed',0)
        finally:
            s.actions=before_actions
        return dict(tag=tag,**weighted_metrics(rows),gs=0 if tag=='init' else episodes*8)
    evals=[frozen_eval('init')]
    ledger=[];changes=[]
    for idx in range(1,episodes+1):
        scene=int(stable_seed('MULTISCALE-native-train',seed,idx))
        env=inv.world(cfg,scene,'train')
        progress=at.PeriodUpdates(cfg,s,replay,idx)
        rows,credits,trans=at.episode(cfg,env,d,s,gate,scene,'train',idx,
                                     period_updates=progress)
        update=at.update(cfg,d,s,dopt,replay,gate,gate_opt,
                         rows,credits,trans,idx,idx-1,period_updates=progress)
        changes.append(dict(episode=idx,gs=idx*8,
            d_grad=update.get('d_gradient'),t_grad=update.get('macro_gradient'),
            s_updates=update.get('s_updates_this_episode'),
            d_samples=update.get('d_samples'),
            t_samples=update.get('macro_policy_samples'),
            s_updates_total=s.updates))
        for i,row in enumerate(rows):
            ledger.append(dict(seed=seed,independent_episode=idx,
                local_window=i+1,training_gs=(idx-1)*8+i+1,
                raw_reward=row['reward_raw'],
                e2e_penalized=row['e2e_penalized'],
                censored=len(row['censored_requests']),
                requests=row['requests'],action=row['action'],
                d_sampled=row.get('d_logp') is not None,
                t_sampled=row.get('gate_logp') is not None,
                physical_continuity='only_within_this_8_window_episode'))
    evals.append(frozen_eval('last'))
    return dict(seed=seed,episodes=episodes,gs=episodes*8,
        native_physics='original event queue and KKT, 24-second windows',
        network_D='research.D_LEARNED.policy.DirectMatrixPolicy',
        network_S=type(s).__name__,
        network_T='adaptive_training.Gate(12 feature) not the 74-feature native T',
        original_continuous_7200s=False,physical_episodes_independent=True,
        d_parameters_changed=freeze_digest(d.parameters())!=start_d,
        t_parameters_changed=freeze_digest(gate.parameters())!=start_t,
        s_optimizer_updates=s.updates,
        evaluations=evals,updates=changes,raw_training=ledger)


def run(seeds=(20261113,20261117),episodes=2):
    return dict(training_type='original_neural_optimizer_smoke_not_multiscale_acceptance',
        seeds=[run_seed(seed,episodes=episodes) for seed in seeds],
        qualification='Independent 8GS episodes are NOT one continuous trajectory. '
        'No 7200s state/cost calibration or 74D TimingAgent acceptance.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[20261113,20261117])
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.episodes<1:p.error('At least one eight-window episode required')
    report=run(args.seeds,args.episodes)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for x in report['seeds']:
        print(json.dumps(dict(seed=x['seed'],changes=x['updates'],
            frozen=x['evaluations'],d_moved=x['d_parameters_changed'],
            t_moved=x['t_parameters_changed'])),flush=True)

if __name__=='__main__':main()
