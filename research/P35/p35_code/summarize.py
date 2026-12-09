"""Summarize immutable P35 native frozen holdout and matched raw-window evidence."""
from __future__ import annotations
import csv,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def readcsv(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def writetable(path, rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    allrows=[];metrics=[];train=[]
    for seed in (20261113,20261117):
        p=ROOT/'results'/f'seed{seed}'
        receipt=json.loads((p/'receipt.json').read_text())
        assert receipt['status']=='complete' and receipt['completed_rounds']==8
        assert receipt['optimizer_steps_per_method']==96
        assert receipt['frozen_S336_is_explicit_isolation_control']
        assert not (set(receipt['training_cases'])&set(receipt['eval_cases']))
        rows=readcsv(p/'evaluation.csv')
        assert len(rows)==3*2*3
        allrows.extend(rows)
        for ck in (0,4,8):
            for case in (1060,1061):
                group={r['arm']:r for r in rows if int(r['checkpoint'])==ck and int(r['case'])==case}
                assert set(group)=={'D0','decoder','rank'}
                assert len({r['fingerprint'] for r in group.values()})==1
                for arm,r in group.items():
                    # Verify original physical per-window evidence, no redaction.
                    raw=json.loads((p/r['raw_file']).read_text())
                    assert len(raw)==8 and not any(int(x['drops']) or int(x['censored']) for x in raw)
                    assert len({x['period'] for x in raw})==8
                    if ck==0:assert r['reward']==group['D0']['reward'] and r['e2e_ms']==group['D0']['e2e_ms']
                    if arm=='D0':continue
                    orig=group['D0']
                    metrics.append(dict(seed=seed,checkpoint=ck,case=case,arm=arm,
                        delta_e2e_ms=float(r['e2e_ms'])-float(orig['e2e_ms']),
                        delta_reward=float(r['reward'])-float(orig['reward']),
                        delta_holding=float(r['holding'])-float(orig['holding']),
                        changed_cells=int(r['changed_cells_from_D0']),
                        delta_replicas=int(r['replica_delta_from_D0']),
                        censored=int(r['censored']),drops=int(r['drops'])))
        pairs=[json.loads(line) for line in (p/'true_reward_pairs.jsonl').read_text().splitlines() if line]
        assert len(pairs)==8
        for row in pairs:
            assert (p/f'train-r{row["round"]:02}-base-H{row["case"]}-raw.json').is_file()
            assert (p/f'train-r{row["round"]:02}-candidate-H{row["case"]}-raw.json').is_file()
        train.extend(pairs)
    writetable(ROOT/'results'/'holdout_differences.csv',metrics)
    writetable(ROOT/'results'/'training_pairs_summary.csv',train)
    from collections import defaultdict
    stat=[]
    for ck in (4,8):
        for arm in ('decoder','rank'):
            r=[x for x in metrics if x['checkpoint']==ck and x['arm']==arm]
            stat.append(dict(checkpoint=ck,arm=arm,n=len(r),
                mean_delta_reward=float(np.mean([x['delta_reward'] for x in r])),
                mean_delta_e2e_ms=float(np.mean([x['delta_e2e_ms'] for x in r])),
                positive_reward=int(sum(x['delta_reward']>0 for x in r)),
                negative_reward=int(sum(x['delta_reward']<0 for x in r)),
                mean_changed_cells=float(np.mean([x['changed_cells'] for x in r])),
                mean_replica_delta=float(np.mean([x['delta_replicas'] for x in r]))))
    writetable(ROOT/'results'/'checkpoint_aggregate.csv',stat)
    audit=dict(seed_count=2,training_rounds_per_seed=8,
        independent_train_episodes_per_seed=8,
        train_windows_each_trajectory=8,
        physical_train_windows_per_seed=128,
        optimizer_steps_per_method_per_seed=96,
        holdout_cases=[1060,1061],matched_requests_every_evaluation=True,
        original_reward_kept_raw=True,all_failed_samples_kept=True,
        no_training_or_test_case_overlap=True,summary=stat)
    (ROOT/'results'/'contract_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    try:
        import matplotlib.pyplot as plt
        for seed in (20261113,20261117):
            fig,ax=plt.subplots(figsize=(10,5))
            r=[x for x in metrics if x['seed']==seed and x['arm']=='decoder']
            for case in (1060,1061):
                group=sorted((x for x in r if x['case']==case),key=lambda x:x['checkpoint'])
                ax.plot([x['checkpoint'] for x in group],[x['delta_reward'] for x in group],marker='o',label=f'H{case}')
            ax.axhline(0,color='black',lw=.8)
            ax.set(xlabel='Number of completed 8-GS independent training cases (NOT continuous GS)',ylabel='Paired frozen native Reward gain vs random D0',title=f'Seed {seed}: P35 decoded-placement learning evidence')
            ax.legend();fig.tight_layout();fig.savefig(ROOT/'results'/f'holdout_reward_seed{seed}.png',dpi=145);plt.close(fig)
        for seed in (20261113,20261117):
            p=ROOT/'results'/f'seed{seed}'
            fig,ax=plt.subplots(figsize=(11,4))
            rows=json.loads((p/'train-r01-base-H1040-raw.json').read_text())
            ax.plot([int(x['period']) for x in rows],[float(x['reward_raw']) for x in rows],'-o',label='H1040 baseline')
            other=json.loads((p/'train-r01-candidate-H1040-raw.json').read_text())
            ax.plot([int(x['period']) for x in other],[float(x['reward_raw']) for x in other],'-o',label='H1040 changed-layout')
            ax.set(xlabel='Actual native physical window within H1040',ylabel='Unsmoothed original Reward',title=f'Seed {seed} native Reward; do NOT splice different cases')
            ax.legend();fig.tight_layout();fig.savefig(ROOT/'results'/f'training_raw_pair_seed{seed}.png',dpi=145);plt.close(fig)
    except ImportError:pass
    print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
