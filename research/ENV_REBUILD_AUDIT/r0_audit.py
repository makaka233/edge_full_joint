"""Rebuild factual receipts without treating alternating episodes as one trajectory."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

BASE = '46676aa13c1702d09ba8d23ab5a6f89f88ebd87c'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=lambda x: x.tolist()), encoding='utf-8')


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def main(args):
    from research.D_LEARNED.report import training_windows
    from edge_joint import matched_service as native
    from scripts import exp115_train, exp115_parallel
    from contextlib import nullcontext
    from dataclasses import asdict
    from research.D_LEARNED.evaluate import restored
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    study = args.history / 'runs/results/DST_cold_v2_4400'
    ledger, trajectories, sources, models = [], [], {}, []
    missing_fields = ['p99_ms', 'users', 'region_service_demand', 't_probability', 's_version_at_dispatch',
                      's_updates_at_dispatch', 'cpu_queue', 'link_queue', 'terminal_unfinished']
    for seed in range(20261113, 20261118):
        records = training_windows(study, seed, 704)
        worker = study / f'training/workers/paired/{seed}'
        receipts = []
        for p in sorted((study / f'training/episodes/paired/{seed}/training').glob('*.json')):
            d = read(p)
            if min(r['training_gs'] for r in d['rows']) > 704:
                continue
            sources[str(p)] = sha(p)
            receipts.append((p, d))
        receipts.sort(key=lambda item: item[1]['meta']['training_start'])
        native_rows = iter(lines(worker / 'native.jsonl'))
        sources[str(worker/'native.jsonl')]=sha(worker/'native.jsonl')
        details = {}
        for p, d in receipts:
            meta = d['meta']
            for r in d['rows']:
                gs = r['training_gs']
                item = dict(source=str(p), trajectory=f'{seed}:{meta["case_id"]}',
                            physical_period=r['period'], continuous_horizon=8,
                            completed_e2e_ms=r.get('completed_e2e_ms'), **{k: None for k in missing_fields})
                if r['period'] == 8:
                    item['terminal_unfinished'] = d['summary']['terminal_backlog']
                if meta['run'].startswith('ds_'):
                    n = next(native_rows)
                    assert n['period'] == r['period'] and abs(n['reward_raw']-r['raw_reward']) < 1e-12
                    item.update({k: n.get(k) for k in ('trace_sha256','active_matrix','old_matrix','backlog_in')})
                details[gs] = item
            trajectories.append(dict(seed=seed, trajectory=f'{seed}:{meta["case_id"]}',
                source=str(p), windows=8, first_gs=d['rows'][0]['training_gs'], last_gs=d['rows'][-1]['training_gs'],
                genuine_terminal=True, physical_seconds=200, summary_p99_ms=d['summary']['penalized_p99_ms']))
        for cycle in (0, 1):
            p = worker / f'timing.{cycle}.jsonl'
            sources[str(p)] = sha(p)
            pairpath=worker/f'pairs.{cycle}.jsonl'
            sources[str(pairpath)]=sha(pairpath)
            probabilities={r['period']:r['probability'] for r in lines(pairpath)}
            if cycle==0:
                shadowpath=worker/'shadow_decisions.jsonl'
                sources[str(shadowpath)]=sha(shadowpath)
                probabilities.update({r['period']:r['behavior_redeploy_probability'] for r in lines(shadowpath)})
            for r in lines(p):
                period = r['period']
                gs = (64+period if period <= 32 else 64+period+8*((period-33)//8)) if cycle == 0 else 368+period+8*((period-1)//8)
                if gs > 704:
                    continue
                details[gs] = dict(source=str(p), trajectory=f'{seed}:EXP115.20261113.T.{cycle}',
                    physical_period=period, continuous_horizon=168, completed_e2e_ms=1000*r['e2e_completed'],
                    **{k: None for k in missing_fields},
                    **{k: r.get(k) for k in ('trace_sha256','active_matrix','old_matrix','candidate_matrix','backlog_in')})
                details[gs]['t_probability']=probabilities.get(period)
            trajectories.append(dict(seed=seed,trajectory=f'{seed}:EXP115.20261113.T.{cycle}',source=str(p),windows=168,
                first_gs=65 if cycle==0 else 369,last_gs=360 if cycle==0 else 696,genuine_terminal=True,physical_seconds=4040))
        for row in records:
            row.update(details[row['training_gs']])
            matrix = row.get('active_matrix')
            if matrix:
                bits = np.unpackbits(np.frombuffer(bytes.fromhex(matrix), dtype=np.uint8))
                old = np.unpackbits(np.frombuffer(bytes.fromhex(row['old_matrix']), dtype=np.uint8))
                row.update(replicas=int(bits.sum()),changed_cells=int(np.sum(bits!=old)),
                           added=int(np.sum((bits==1)&(old==0))),removed=int(np.sum((bits==0)&(old==1))))
            row['missing_fields'] = '|'.join(k for k in missing_fields if row.get(k) is None)
        ledger.extend(records)
        for gs in (0,32,64,96,176,368,704):
            p=study/f'snapshots/{seed}/{gs}.pt'
            meta=read(p.with_suffix('.json'))
            actual=sha(p)
            assert actual==meta['checkpoint_sha256']
            models.append(dict(seed=seed,gs=gs,path=str(p),sha256=actual,counts=meta['counts'],hashes=meta['hashes']))
    assert len(ledger)==3520
    table(out/'reward_ledger.csv',ledger)
    table(out/'trajectory_manifest.csv',trajectories)
    jumps=[]
    for seed in range(20261113,20261118):
        rows=[r for r in ledger if r['seed']==seed]
        for a,b in zip(rows,rows[1:]):
            jumps.append(dict(seed=seed,gs=b['training_gs'],delta_reward=b['reward']-a['reward'],
                delay_contribution=-.01*(b['mean_ms']-a['mean_ms']),holding_contribution=a['holding']-b['holding'],
                switching_contribution=a['switching']-b['switching'],delta_requests=b['requests']-a['requests'],
                previous_trajectory=a['trajectory'],next_trajectory=b['trajectory'],
                physically_adjacent=a['trajectory']==b['trajectory'] and b['physical_period']==a['physical_period']+1,
                explanation='different_physical_trajectories' if a['trajectory']!=b['trajectory'] else 'same_trajectory_mixed_demand_and_actions',
                demand_vs_policy_causal_fraction='not_identifiable_from_observational_logs'))
    for r in jumps:
        assert abs(r['delta_reward']-sum(r[k] for k in ('delay_contribution','holding_contribution','switching_contribution'))) < 1e-9
    table(out/'reward_jump_attribution.csv',jumps)
    native.ROOT = args.runtime / 'private_config'
    native.install('multi')
    exp115_parallel.plan_guard=lambda _:nullcontext()
    candidate=read(Path('runs/results/EXP112/protocol.json'))['candidate']
    model, identity=restored(study/'snapshots/20261113/704.pt')
    case=exp115_train.make_case(20261219,'test',201)
    env=native.world(case,candidate)
    effective=dict(source=BASE,case=case,candidate=candidate,learner_config=asdict(model.cfg),
        world_config=vars(env.c),cost=env.cost,tail_seconds=env.tail,failure_penalty=env.failure_penalty,
        cpu_total=float(env.w.nodes[:,0].sum()),node_count=env.N,stage_count=env.K,link_count=len(env.c.links),
        ap_mbps=env.w.nodes[:,3],resource_spec=env.spec,resource_capacity=env.capacity,
        physical_window_seconds=24,macro_seconds=7200,long_config=env.w.long_config,
        user_plan_summary=env.w.user_plan.summary(env.w.plan_period),
        scheduler_spec=model.s.specification(),timing_system_credit=getattr(model.t,'system_credit',None))
    write(out/'effective_config.json',effective)
    names=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE],text=True).splitlines()
    source={p:sha(Path(p)) for p in names if p.endswith(('.py','.json')) and p.split('/')[0] in ('configs','scripts','edge_d','edge_s','edge_joint','research')}
    write(out/'source_manifest.json',dict(base=BASE,files=source,history_files=sources,models=models,
        python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ('numpy','scipy','torch','networkx','matplotlib','pytest')}))
    historical=json.loads(subprocess.check_output(['git','show',BASE+':runs/results/DST_cold_v2_validation_4400/status.json']))
    local=read(args.history/'runs/results/DST_cold_v2_validation_4400/status.json')
    write(out/'status_evidence.json',dict(committed=historical,local=local,
        local_sha256=sha(args.history/'runs/results/DST_cold_v2_validation_4400/status.json')))
    write(out/'recovery.json',dict(recovered=3520,requested=3520,ratio=1.0,requests=sum(r['requests'] for r in ledger),
        missing_by_field={k:sum(r.get(k) is None for r in ledger) for k in missing_fields+['trace_sha256','active_matrix']},
        chronological_boundaries=sum(not r['physically_adjacent'] for r in jumps),models_verified=len(models)))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figures=args.runtime/'figures';figures.mkdir(parents=True,exist_ok=True)
    for seed in range(20261113,20261118):
        rows=[r for r in ledger if r['seed']==seed]
        fig,axes=plt.subplots(2,1,figsize=(14,7),sharex=True,layout='constrained')
        for trajectory in dict.fromkeys(r['trajectory'] for r in rows):
            segment=[r for r in rows if r['trajectory']==trajectory]
            # Break plotted lines whenever a different physical run intervenes.
            chunks=[]
            for r in segment:
                if not chunks or r['training_gs']!=chunks[-1][-1]['training_gs']+1:chunks.append([])
                chunks[-1].append(r)
            for part in chunks:
                for ax,key in zip(axes,('reward','mean_ms')):
                    ax.plot([r['training_gs'] for r in part],[r[key] for r in part],lw=.8,
                            color='tab:blue' if ':EXP115.20261113.T.' in trajectory else 'tab:orange')
        axes[0].set_ylabel('Raw reward');axes[1].set_ylabel('Penalized E2E (ms)')
        axes[1].set_xlabel('Factual training GS; lines break between physical runs')
        fig.suptitle(f'{seed} | blue: continuous T segments; orange: independent D/S episodes')
        fig.savefig(figures/f'raw_{seed}.png',dpi=150);plt.close(fig)
    print(json.dumps(read(out/'recovery.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--history',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('research/ENV_REBUILD_AUDIT/R0_BASELINE'))
    p.add_argument('--runtime',type=Path,required=True)
    main(p.parse_args())
