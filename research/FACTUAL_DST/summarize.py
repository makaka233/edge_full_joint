"""Pair pre-registered frozen evaluations and plot unsmoothed training observations."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd


PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
SEEDS = PROTOCOL["model_seeds"]
POINTS = PROTOCOL["checkpoint_gs"]
CASES = {str(c['index']) if c['index'] else 'A': c for c in PROTOCOL['fixed_exogenous_tests']}
ARMS = ('native', 'candidate')
METRICS = ['reward', 'mean_ms', 'p99_ms', 'fee', 'severe', 'censored', 'dropped', 'terminal', 'redeploy', 'worst_reward']
RAW = ['raw_reward', 'penalized_e2e_ms']
TRAIN_ID = ['case_id', 'period', 'action', 'requests']
COLORS = {'native': '#366090', 'candidate': '#c44d24', 'cap10.5': '#595959'}
LABELS = {'native': 'Original', 'candidate': 'Factual D/S/T', 'cap10.5': 'Fixed physical policy'}
TITLES = {'923': '923 · new, 168 windows', '924': '924 · new, 168 windows',
          'A': 'A · historical, 168 windows', '101': '101 · historical, 16 windows',
          '102': '102 · historical, 16 windows'}
CJK_FONT=next((f.name for f in font_manager.fontManager.ttflist if f.name.startswith('Noto Sans CJK')),None)
def label(english, chinese):
    return chinese if CJK_FONT else english

if CJK_FONT:
    plt.rcParams['font.family'] = CJK_FONT
    LABELS.update(native='原算法', candidate='事实回报 D/S/T', **{'cap10.5':'固定物理策略'})
    TITLES = {case: f"{case} · {'独立需求' if case in ('923','924') else '历史需求'}，{spec['windows']} 窗"
              for case,spec in CASES.items()}


def frozen_table(directory, max_gs, strict):
    records = []
    for path in sorted(directory.glob('*/summary.json')):
        row = json.loads(path.read_text())
        if row['gs'] > max_gs:
            continue
        with (path.parent/'windows.csv').open('rb') as f:
            checksum = hashlib.file_digest(f, 'sha256').hexdigest()
        if checksum != row['windows_sha256']:
            raise ValueError(f'Changed frozen trajectory {path.parent}')
        case = CASES[row['case']]
        if (row['case_seed'], row['index'], row['periods']) != (case['seed'], case['index'], case['windows']):
            raise ValueError(f'Unregistered trajectory {path.parent}')
        records.append(row)
    if not records:
        raise ValueError(f'No completed frozen trajectories in {directory}')
    table = pd.DataFrame(records).sort_values(['case', 'arm', 'seed', 'gs'])
    if table.duplicated(['case','arm','seed','gs']).any() or table[METRICS].isna().any().any():
        raise ValueError('Repeated or incomplete frozen measurement')
    if (table.groupby('case')[['trace','external','requests']].nunique() != 1).any().any():
        raise ValueError('Compared frozen trajectories have different requests or exogenous conditions')
    if strict:
        seen = set(table[['case', 'arm', 'seed', 'gs']].itertuples(index=False, name=None))
        expected = {(case, arm, seed, gs) for case in CASES for arm in ARMS for seed in SEEDS
                    for gs in POINTS if gs <= max_gs} | {(case,'cap10.5',SEEDS[0],0) for case in CASES}
        if expected != seen:
            raise ValueError(f'Frozen coverage mismatch, missing {sorted(expected - seen)}; extra {sorted(seen - expected)}')
    return table


def native_continuous_gs(cycle, period):
    if cycle == 0 and period <= 32:
        return 64 + period
    start = 96 if cycle == 0 else 368 + 336 * (cycle - 1)
    offset = period - (33 if cycle == 0 else 1)
    return start + 16 * (offset // 8) + offset % 8 + 1


def episode_rows(folder, seed, arm, max_gs):
    for path in sorted(folder.glob('*.json')):
        episode = json.loads(path.read_text())
        name = episode['meta']['run']
        if not name.startswith(('t_', 'ds_', 'warmup_')):
            continue
        for w in episode['rows']:
            gs = int(w['training_gs'])
            if name.startswith('t_'):
                cycle = int(name.split('_')[1])
                gs = native_continuous_gs(cycle, w['period'])
                phase = 'shadow_T' if gs <= 96 else 'T'
            else:
                phase = 'DS'
            if gs <= max_gs:
                yield dict(arm=arm, seed=seed, training_gs=gs, phase=phase, case_id=episode['meta']['case_id'],
                           **{k:w[k] for k in ['period','action','requests',*RAW]})


def training_table(root, max_gs, strict):
    rows = []
    for seed in SEEDS:
        suffix = Path('episodes')/'paired'/str(seed)/'training'
        for base in (root/'native'/'training', root/'native'/'training'/'continuous'):
            rows.extend(episode_rows(base/suffix, seed, 'native', max_gs))
        candidate = root/'candidate'/str(seed)/'windows.jsonl'
        live = []
        if candidate.is_file():
            lines = candidate.read_bytes().splitlines(keepends=True)
            for k,line in enumerate(lines):
                if not strict and k == len(lines)-1 and not line.endswith(b'\n'):
                    break
                w = json.loads(line)
                if int(w['training_gs']) <= max_gs:
                    live.append(dict(arm='candidate', seed=seed, **{k:w[k] for k in ['training_gs','phase',*TRAIN_ID,*RAW]}))
        covered = {int(w['training_gs']): w for w in live}
        for prefix in episode_rows(root/'prefix'/str(seed)/suffix, seed, 'candidate', min(64,max_gs)):
            existing = covered.get(prefix['training_gs'])
            if existing is None:
                rows.append(prefix)
            elif any(abs(existing[k]-prefix[k])>1e-8 for k in RAW):
                raise ValueError(f'Candidate raw prefix differs from its own episode log at seed {seed} GS {prefix["training_gs"]}')
        rows.extend(live)
    frame = pd.DataFrame(rows).sort_values(['arm','seed','training_gs'])
    if frame.duplicated(['arm','seed','training_gs']).any() or frame[RAW].isna().any().any():
        raise ValueError('Duplicate raw training clock or missing measurement')
    by_clock = frame.groupby(['seed','training_gs'])[['phase','case_id','period','requests']].nunique()
    if (by_clock > 1).any().any():
        raise ValueError('Compared training windows have different demand metadata or main clocks')
    if strict:
        for arm in ARMS:
            for seed in SEEDS:
                sub = frame[(frame.arm==arm)&(frame.seed==seed)]
                if set(sub.training_gs) != set(range(1,max_gs+1)):
                    raise ValueError(f'Incomplete raw training trajectory for {arm} seed {seed}')
    return frame


def pairs_and_changes(table):
    index = ['case','seed','gs']
    models = table[table.arm.isin(ARMS)]
    native = models[models.arm=='native'].set_index(index)[METRICS]
    candidate = models[models.arm=='candidate'].set_index(index)[METRICS]
    paired = candidate.subtract(native, axis='index').dropna().reset_index()
    changes = []
    for (case, arm, seed), group in models.groupby(['case','arm','seed']):
        by_gs = group.set_index('gs')[METRICS]
        for first,last in ((0,32),(32,64),(64,96),(96,176),(176,368),(32,368),(32,704),(368,704)):
            if first in by_gs.index and last in by_gs.index:
                delta = (by_gs.loc[last] - by_gs.loc[first]).to_dict()
                changes.append(dict(case=case, arm=arm, seed=seed, first_gs=first, last_gs=last, **delta))
    changes = pd.DataFrame(changes, columns=['case','arm','seed','first_gs','last_gs',*METRICS])
    keys = ['case','seed','first_gs','last_gs']
    delta = changes[changes.arm=='candidate'].set_index(keys)[METRICS].subtract(
        changes[changes.arm=='native'].set_index(keys)[METRICS]).dropna().reset_index()
    return paired, changes, delta


def seed_means(table, keys):
    # Average over model seeds, never over heterogeneous request traces or windows.
    return table.groupby(keys).agg(n_seeds=('seed','nunique'), **{k:(k,'mean') for k in METRICS}).reset_index()


def variability(table, directory):
    # A fixed policy has no within-trajectory training. Its variability and paired
    # residuals are descriptive measurements, without treating adjacent windows as iid.
    rows=[]
    for case, group in table.groupby('case'):
        ref = group[group.arm=='cap10.5']
        if ref.empty:
            continue
        def windows(row):
            file = directory/f'{row.arm}_{row.seed}_{row.gs}_{row.case}'/'windows.csv'
            return pd.read_csv(file).set_index('period')
        rule = windows(next(ref.itertuples()))
        for record in group[group.arm.isin(ARMS)].itertuples():
            observed=windows(record)
            if not observed[['external_sha256','trace_sha256']].equals(rule[['external_sha256','trace_sha256']]):
                raise ValueError('Per-window request pairing to the physical rule failed')
            reward=observed.reward_raw
            ref_reward=rule.reward_raw
            rows.append(dict(case=case, arm=record.arm, seed=record.seed, gs=record.gs,
                             policy_reward_sd=reward.std(), rule_reward_sd=ref_reward.std(),
                             policy_minus_rule_reward_sd=(reward-ref_reward).std(),
                             policy_rule_reward_correlation=reward.corr(ref_reward)))
    return pd.DataFrame(rows)


def frozen_plot(table, bounds, cases, start, path):
    fig, axes = plt.subplots(2,len(cases),figsize=(4.2*len(cases),6.25),squeeze=False,sharex='col')
    for col, case in enumerate(cases):
        group = table[table.case==case]
        for row, (metric,unit) in enumerate((('reward',label('Mean raw reward','平均原始 Reward')),
                                              ('mean_ms',label('Penalized E2E (ms)','平均惩罚时延（ms）')))):
            ax = axes[row,col]
            for arm in ARMS:
                data = group[(group.arm==arm)&(group.gs>=start)]
                for _, runs in data.groupby('seed'):
                    ax.plot(runs.gs,runs[metric],color=COLORS[arm],lw=.8,alpha=.3,zorder=1)
                mean = data.groupby('gs')[metric].mean()
                ax.plot(mean.index,mean,color=COLORS[arm],label=LABELS[arm],lw=1.8,marker='o',ms=3)
            ref=group[group.arm=='cap10.5']
            if len(ref):
                ax.axhline(ref[metric].iloc[0],color=COLORS['cap10.5'],ls=':',lw=1.3,label=LABELS['cap10.5'])
            if case in bounds:
                key = 'reward_upper' if metric=='reward' else 'mean_ms_lower'
                ax.axhline(bounds[case][key],color='#348375',ls='--',lw=1.1,label=label('Optimistic physical bound','乐观物理界'))
            ax.set_ylabel(unit)
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
            if row==0: ax.set_title(TITLES[case],fontsize=10.5)
            if row==1: ax.set_xlabel(label('Training GS','训练 GS'))
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9)
    fig.suptitle(label('Frozen evaluation · bold lines show the seed mean, thin lines show each seed',
                       '冻结策略评估   |   粗线为种子均值，细线为各模型种子'),fontsize=11)
    fig.tight_layout(rect=(0,.09,1,.96))
    fig.savefig(path,dpi=165,bbox_inches='tight'); plt.close(fig)


def training_plot(table,path):
    fig,axes=plt.subplots(len(SEEDS),2,figsize=(12,6.75),sharex=True)
    for i,seed in enumerate(SEEDS):
        for j,(col,unit) in enumerate(zip(RAW,(label('Raw reward','原始 Reward'),label('Penalized E2E (ms)','惩罚时延（ms）')),strict=True)):
            ax=axes[i,j]
            for arm in ARMS:
                g=table[(table.arm==arm)&(table.seed==seed)]
                ax.plot(g.training_gs,g[col],color=COLORS[arm],lw=.65,alpha=.76,label=LABELS[arm])
            ax.axvline(64,color='.45',ls=':',lw=.8)
            ax.axvline(96,color='.45',ls=':',lw=.8)
            ax.set_ylabel(unit); ax.set_title(f'{label("Model seed","模型种子")} {seed}',fontsize=10)
            ax.grid(axis='y',alpha=.2); ax.spines[['top','right']].set_visible(False)
            if i==len(SEEDS)-1: ax.set_xlabel(label('Training GS','训练 GS'))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9)
    fig.suptitle(label('Raw training windows · vertical lines at GS 64 and 96',
                       '逐窗训练观测   |   竖线标出 64 GS 热身结束及 96 GS 强制部署结束'),fontsize=11)
    fig.tight_layout(rect=(0,.06,1,.96)); fig.savefig(path,dpi=165,bbox_inches='tight'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-gs',type=int,choices=POINTS[1:],default=704)
    p.add_argument('--partial',action='store_true',help='Permit missing jobs while training/evaluations are in progress')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    table=frozen_table(a.root/'frozen',a.max_gs,not a.partial)
    raw=training_table(a.root,a.max_gs,not a.partial)
    paired,changes,difference=pairs_and_changes(table)
    bfile=a.root/'bounds'/'bounds.json'
    bounds={r['case']:r for r in json.loads(bfile.read_text())} if bfile.is_file() else {}
    files={'frozen':table, 'training_windows':raw, 'paired_candidate_minus_native':paired,
           'within_arm_changes':changes,'paired_change_differences':difference,
           'paired_seed_means':seed_means(paired,['case','gs']),
           'fixed_policy_window_variability':variability(table,a.root/'frozen')}
    for name,frame in files.items():
        frame.to_csv(a.output/f'{name}.csv',index=False)
    frozen_plot(table,bounds,['923','924'],0,a.output/'new_workloads.png')
    frozen_plot(table,bounds,['923','924'],32,a.output/'new_workloads_after32.png')
    frozen_plot(table,bounds,['A','101','102'],0,a.output/'historical_workloads.png')
    training_plot(raw,a.output/'raw_training.png')
    print(f'{len(raw)} training windows, {len(table)} frozen trajectories, {len(paired)} paired measurements')


if __name__ == '__main__':
    main()
