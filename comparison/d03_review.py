"""Read-only D03 analysis of a finished run. No simulator clock advancement."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np
import torch

from comparison.d03 import (INITS, INTERVAL, LIMIT, MILESTONES, SIGMA, TRAIN,
                            VALID, checkpoint, fingerprint, summarize)
from comparison.d01 import initial_state, require
from comparison.d02 import save
from simulation.environment import Runner
from simulation.native.paths import PROJECT, RESULTS
from simulation.reward import holding_cost, legal, switch_cost, system_reward


def diagnosis(rows, static):
    """Apply protocol cutoffs separately for each initialization."""
    assert tuple(r['step'] for r in rows) == MILESTONES
    base, _, *late = rows
    start = base['mean']['startup']
    curve = [v['mean']['startup'] for v in late]
    spread = max(curve)-min(curve)
    plateau = spread <= .05+1e-12
    quick = plateau and curve[0]-start >= .10-1e-12 and min(curve)-start >= .05-1e-12
    matched = static['settled'] == len(VALID) and all(
        x[k]['settled'] == len(VALID) for x in late for k in ('mean', 'hold'))
    benefit = None
    if matched:
        benefit = all(
            all(x['mean']['weighted_ms'] <= other['weighted_ms'] and
                x['mean']['reward'] >= other['reward'] for other in (static, x['hold']))
            and (x['mean']['weighted_ms'] < x['hold']['weighted_ms']
                 or x['mean']['reward'] > x['hold']['reward']) for x in late)
    return dict(late_spread=spread, plateau=plateau, fast_start=quick, matched=matched,
                dynamic_gain=benefit, effective_fast=quick and benefit is True,
                near_constant_initial=base['history_bits'] <= 9,
                early_history_loss=base['history_bits'] > 9 and all(x['history_bits'] <= 9 for x in late),
                near_constant_steps=[x['step'] for x in rows if x['history_bits'] <= 9],
                noise_contraction_steps=[x['step'] for x in rows if x['noise_bits'] < .2*base['noise_bits']])


def verify_arm(periods, actions, result):
    assert 1 <= len(periods) == len(actions) <= 2
    for i, (period, x) in enumerate(zip(periods, actions)):
        assert x.dtype == bool and legal(x) and period['matrix'] == fingerprint(x.tobytes())
        assert period['copies'] == x.sum() and period['holding'] == holding_cost(x)
        k = period['passed']
        assert 0 <= k <= 240 and (k < 240) == (max(period['pending']) > LIMIT)
        assert period['elapsed'] == INTERVAL*(i*240 + k + int(k < 240))
    assert (len(periods) == 2) == (periods[0]['passed'] == 240)
    count = sum(p['passed'] for p in periods)
    assert count == result['passed'] and result['startup'] == count/480
    final = result['complete']
    if final is not None:
        assert count == 480 and final['switch'] == switch_cost(*actions)
        assert final['counts'] == np.diff([0]+[p['admitted'] for p in periods]).tolist()
        raw = [system_reward(m, p['holding'], i*final['switch'])
               for i, (m, p) in enumerate(zip(final['means'], periods))]
        assert final['raw'] == raw and sum(raw) == final['reward']
        np.testing.assert_allclose(final['e2e_ms'], 1000*np.average(final['means'], weights=final['counts']))
        if 'second' in result:
            assert final['p99_ms'] >= final['p95_ms'] > 0.


@torch.no_grad()
def inspect_policy(run, init, step, obs, masks, previous, ref, arrays):
    actor = checkpoint(run, init, step)
    z = actor(obs)
    x = actor.decode(z).numpy()
    for seed in VALID:
        np.testing.assert_array_equal(x, masks[f'mean-{init}-{step}-{seed}-0'])
    v, bias = z[-896:].double(), actor.extra_bias.flatten().double()
    arrays[f'center-{init}-{step}'] = z.numpy()
    arrays[f'bias-{init}-{step}'] = bias.numpy()
    if step == 0:
        ref.update(v=v, bias=bias, x=x)
    # Post-hoc diagnostics only. Never install or score these mixed outputs.
    frozen = z.clone()
    frozen[-896:] = ref['v']
    rebias = z.clone()
    rebias[-896:] = v - bias + ref['bias']
    # Non-witness extras require a positive V. Union bound also holds if
    # eligibility or ordering discards a positive draw.
    expected = float((.5*torch.erfc(-v/(SIGMA*np.sqrt(2)))).sum())
    delta = v-ref['v']
    return x, dict(copies=int(x.sum()), from_start=int((x != ref['x']).sum()),
                   from_previous=None if previous is None else int((x != previous).sum()),
                   copies_with_initial_v=int(actor.decode(frozen).sum()),
                   copies_with_initial_bias=int(actor.decode(rebias).sum()),
                   mean_v=float(v.mean()), max_v=float(v.max()), positive_v=int((v > 0).sum()),
                   expected_positive_v=expected, prob_any_extra_upper=min(1., expected),
                   bias_drift_max=float((bias-ref['bias']).abs().max()),
                   negative_shifts=int((delta < 0).sum()), avg_shift=float(delta.mean()),
                   common_shift_energy_fraction=float(delta.mean()**2/delta.square().mean())
                   if delta.any() else None)


def review(run, out):
    def read(name):
        return json.loads((run/name).read_text(encoding='utf-8'))
    manifest = read('manifest.json')
    identity = read('identity.json')
    assert identity['sha'] == manifest['sha'] and tuple(identity['train']) == TRAIN
    assert identity['sigma'] == SIGMA and tuple(identity['milestones']) == MILESTONES
    assert tuple(identity['validation']) == VALID and set(TRAIN).isdisjoint(VALID)
    for name, digest in manifest['files'].items():
        assert Path(name).name == name and fingerprint((run/name).read_bytes()) == digest
    xml = run/'validation/tests.xml'
    tests = ElementTree.parse(xml).findall('.//testcase')
    assert tests and not any(len(case) for case in tests)
    audit = read('validation/audit.json')
    assert audit['status'] == 'PASS' and audit['source_sha256'] == identity['runtime']['source_sha256']
    with np.load(run/'training.npz') as data:
        train = dict(data)
    with np.load(run/'evaluation.npz') as data:
        masks = dict(data)
    for x in itertools.chain(train.values(), masks.values()):
        assert x.dtype == bool and all(legal(m) for m in x.reshape(-1, 28, 32))
    records = [read(f'step-{i}-{k:02}.json') for i in INITS for k in range(1, 13)]
    training = {}
    for init in INITS:
        steps = [r for r in records if r['init'] == init]
        updates, pairs = 0, {s: [] for s in TRAIN}
        for r in steps:
            updates += int(r['norm'] > 0)
            assert r['updates'] == updates and len(r['arms']) == 6
            for j, seed in enumerate([7401, 8402, TRAIN[2+(r['step']-1)%2]]):
                pair = r['arms'][2*j:2*j+2]
                for a, sign in zip(pair, ['+1','-1']):
                    assert a['tape'] == seed and a['label'] == f"train-{init}-{r['step']}-{seed}-{sign}"
                    xs = [train[a['label']+f'-{k}'] for k in range(len(a['periods']))]
                    verify_arm(a['periods'], xs, a)
                pairs[seed].append(pair)
            assert r['score'] == np.mean([a['startup'] for a in r['arms']])
        detail = {}
        for seed, group in pairs.items():
            arms = list(itertools.chain.from_iterable(group))
            detail[seed] = dict(n=len(arms), paired_first_ties=sum(a['passed'] == b['passed'] < 240
                                                                  for a, b in group),
                                reached=sum(len(a['periods']) == 2 for a in arms),
                                settled=sum(a['complete'] is not None for a in arms),
                                passed=[a['passed'] for a in arms])
        training[init] = dict(updates=updates, by_demand=detail,
                              rounds=[dict(step=r['step'], startup=r['score'], norm=r['norm'],
                                           reached=sum(len(a['periods']) == 2 for a in r['arms']),
                                           copies=[a['periods'][0]['copies'] for a in r['arms']]) for r in steps])
    roots = [read(p.name) for q in ('mean', 'sample', 'static') for p in sorted(run.glob(q+'-*.json'))]
    assert len(roots) == 76
    for root in roots:
        assert root['tape'] in VALID and root['name'].endswith('-'+str(root['tape']))
        for key, obj in root['outcomes'].items():
            xs = [masks[root['name']+'-0']]
            periods = [root['prefix']]
            if obj['second'] is not None:
                periods.append(obj['second'])
                xs.append(masks[obj['label']+'-1'])
                assert obj['changed_bits'] == (xs[0] != xs[1]).sum()
                if key == 'hold':
                    assert obj['changed_bits'] == 0
            verify_arm(periods, xs, obj)
    assert len({r['prefix']['matrix'] for r in roots if r['name'].startswith('static-')}) == 1
    probes = read('probes.json')
    summary = summarize(roots, probes)
    assert summary == read('summary.json')
    seconds = sum(a['seconds'] for r in records for a in r['arms'])
    assert seconds == manifest['train_seconds']
    seconds += sum(r['seconds']+sum(v['seconds'] for v in r['outcomes'].values()) for r in roots)
    if manifest['restore_checked']:
        restore = read('restore.json')
        assert restore['observations'][0] == restore['observations'][1]
        seconds += restore['seconds']
    assert seconds == manifest['physical_seconds']
    runner = Runner()
    try:
        empty = initial_state(runner)
    finally:
        runner.close()
    arrays, verdict = {}, {}
    for init in INITS:
        rows = [r for r in summary['results'] if r['init'] == init]
        verdict[init] = diagnosis(rows, summary['static'])
        previous, ref = None, {}
        for r in rows:
            step = r['step']
            previous, r['cold'] = inspect_policy(run, init, step, empty, masks, previous, ref, arrays)
            keys = [f'probe-{init}-{step}-{seed}' for seed in VALID]
            xs = np.stack([masks[key] for key in keys])
            draws = np.stack([masks[key+'-draws'] for key in keys])
            assert len(np.unique(xs, axis=0)) == r['exact_layouts']
            assert np.mean([(x != y).sum() for x, y in itertools.combinations(xs, 2)]) == r['history_bits']
            np.testing.assert_allclose((xs[:, None] != draws).sum((-1,-2)).mean(), r['noise_bits'])
            counts = draws.sum((-1, -2))
            r['probe'] = dict(mean_copies=xs.sum((1,2)).tolist(), draws_at_minimum=int((counts==28).sum()),
                              draw_count=int(counts.size), min_copies=int(counts.min()), max_copies=int(counts.max()),
                              mean_unique_draws=float(np.mean([len(np.unique(d, axis=0)) for d in draws])))
    assert sum(v['updates'] for v in training.values()) == manifest['actual_updates']
    assert sum(v['settled'] for v in records) == manifest['train_complete']
    np.savez_compressed(out/'cold_latents.npz', **arrays)
    plot(out, summary)
    save(out/'verification.json', dict(sha=identity['sha'], verified_files=len(manifest['files']),
         review_sha=subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROJECT, text=True).strip(),
         manifest_sha256=fingerprint((run/'manifest.json').read_bytes()),
         centers_sha256=fingerprint((out/'cold_latents.npz').read_bytes()),
         chart_sha256=fingerprint((out/'convergence.png').read_bytes()),
         audit_sha256=fingerprint((run/'validation/audit.json').read_bytes()),
         test_xml_sha256=fingerprint(xml.read_bytes()), test_count=len(tests), configuration=audit['status'],
         train_arms=sum(len(r['arms']) for r in records), evaluation_prefixes=len(roots),
         checked_masks=sum(x.size//896 for x in itertools.chain(train.values(), masks.values())),
         decisions=verdict, training=training, validation=summary,
         tests=[t.get('classname')+'.'+t.get('name') for t in tests]))


def plot(out, summary):
    os.environ['MPLCONFIGDIR'] = str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import PercentFormatter

    cn = next((name for name in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC')
               if name in font_manager.get_font_names()), None)
    if cn:
        plt.rcParams['font.family'] = cn
    plt.rcParams['axes.unicode_minus'] = False
    fig, grid = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.26, h_pad=.18, hspace=.03, wspace=.03)
    panels = [('首装副本数', 'First placement copies', lambda r: r['copies']),
              ('验证需求通过的检查点比例', 'Held-out startup progress', lambda r: r['mean']['startup']),
              ('只替换历史时的平均差异位数', 'Mean changed bits across histories', lambda r: r['history_bits']),
              ('随机提案与均值部署的平均差异位数', 'Mean changed bits under exploration', lambda r: r['noise_bits'])]
    for i, (axis, (title, fallback, value)) in enumerate(zip(grid.flat, panels)):
        axis.set_title(title if cn else fallback, loc='left', pad=10, fontsize=13, color='#173249')
        axis.spines[['top','right','left']].set_visible(False)
        axis.spines['bottom'].set_color('#C6D6DF')
        axis.tick_params(length=0, pad=6, labelcolor='#385468')
        axis.set_xticks(MILESTONES)
        axis.grid(axis='y', color='#E2EBEF', lw=.85)
        axis.set_axisbelow(True)
        if i == 0:
            axis.axhline(28, color='#76838E', ls='--', lw=1.2, label='覆盖下限' if cn else 'Minimum')
        elif i == 1:
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.axhline(summary['static']['startup'], color='#76838E', ls='--', lw=1.3,
                         label='固定部署' if cn else 'Static')
        elif i == 2:
            axis.axhline(9, color='#76838E', ls='--', lw=1.2, label='近固定阈值' if cn else 'Near-constant')
        for init, col, marker in zip(INITS, ['#BA4B25', '#007675'], ['o', 's']):
            vals = [value(r) for r in summary['results'] if r['init']==init]
            axis.plot(MILESTONES, vals, marker=marker, lw=2.2, markersize=6, color=col,
                      label=('初始化 ' if cn else 'Init ')+str(init))
        axis.set_ylim(bottom=0, top=axis.get_ylim()[1]*1.12)
        if i >= 2:
            axis.set_xlabel('训练轮次' if cn else 'Round', color='#385468')
        if i in (1, 3):
            axis.legend(frameon=False, fontsize=9, loc='best', ncol=2)
    fig.savefig(out/'convergence.png', dpi=155, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(__debug__, 'Assertions must be enabled')
    run, out = args.review.resolve(), args.output.resolve()
    require(all(p != RESULTS.resolve() and p.is_relative_to(RESULTS.resolve()) for p in (run, out)),
            'Use project results directories')
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    review(run, out)


if __name__ == '__main__':
    main()
