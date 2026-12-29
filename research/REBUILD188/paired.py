"""Paired analysis of saved REBUILD188 long streams, without a simulator.

python -B research/REBUILD188/paired.py --sources G1 T1 --steps 32 512
python -B research/REBUILD188/paired.py --ablations

By default compare all main runs at 32, 512, 1024, 1536 and 2048. At the final
step also include completed G interventions, listing any unavailable ones.
--ablations requires the full registered intervention set. Use --tag for a
new independent output name. An existing file is never overwritten.
"""
import argparse
from dataclasses import dataclass
import hashlib
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT/'runs'/'results'/'REBUILD188'
SEEDS = (188921, 188922, 188923)
PERIODS = 168
STEPS = (32, 512, 1024, 1536, 2048)
MODE = 14
TAGS = ('uniform', 'graph', 'history', 'prefix', 'fixed')
INPUTS = ('seed', 'mode', 'index', 'draw', 'fingerprint', 'arrived', 'frame', 'network', 'factor')
PARTS = ('cpu_ms', 'wire_ms', 'access_ms', 'cpu_excess_ms', 'wire_excess_ms', 'tail_ms')
VERSION_KEYS = ('dll_sha256', 'manifest_sha256', 'table_sha256', 'queue_definition', 'served_definition')


def require(condition, context):
    if not condition:
        raise ValueError(f'REBUILD188 comparison rejected: {context}')


def equal(a, b):
    return math.isclose(a, b, rel_tol=3e-8, abs_tol=1e-4)


def read(path):
    require(path.resolve().is_relative_to(ROOT.resolve()), path)
    return path.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Point:
    seed: int
    index: int
    n: int                    # new arrivals, recovered by differencing the cumulative counter
    cost: float               # interval residence, including terminal settlement on the last step
    parts: tuple
    pending: int              # before settlement, including on the last step
    prior: int                # at the beginning of the period
    deployment: str           # hash of packed binary matrix, used to verify the fixed control

    @property
    def severe(self):
        return self.pending > 10_000

    @property
    def normal(self):
        return self.pending <= 300 and self.cost < 2*self.n

    @property
    def ms(self):
        return 1000*self.cost/self.n


def flow(folder, spec, periods, external, fixed=False):
    seed, mode = spec['seed'], spec['mode']
    path = folder/f'm{mode}_s{seed}.jsonl'
    data = read(path)
    require(mode == MODE and spec['path'] == path.name and spec['periods'] == periods
            and digest(data) == spec['sha256'], path)
    rows = []
    fingerprint = hashlib.sha256()
    arrivals = completed = pending = total = 0
    for index, line in enumerate(data.splitlines()):
        r = json.loads(line)
        key = (seed, index)
        draw = int(np.random.SeedSequence([188, seed, index, 3]).generate_state(1)[0])
        tokens = tuple(r[k] for k in INPUTS)
        fingerprint.update((' '.join(map(str, tokens))+'\n').encode())
        budget = tuple(tuple(r[k]) for k in ('contract','supply','throttled_s','rate_changes'))
        require(tokens+budget == external.setdefault(key, tokens+budget),
                (path,index,'unmatched inputs, draws or supply'))
        require(r['seed'] == seed and r['mode'] == mode and r['index'] == index and r['draw'] == draw
                and r['network'] == spec['network'] and r['factor'] == spec['factor']
                and r['reused'] == (fixed and index >= 4), (path, index, 'stimulus'))
        matrix = digest(bytes.fromhex(r['x_hex']))
        if r['reused']:
            require(matrix == rows[3].deployment and 'replay' not in r, (path, index, 'fixed matrix'))
        else:
            require(0 <= r['replay'] <= 1.e-7, (path, index, 'policy'))
        n = r['arrived']-arrivals
        parts = (*r['parts'], r['cpu_wait_s'], r['wire_wait_s'], r['tail_s'])
        total += r['request_s']
        require(n > 0 and r['completed'] >= completed and r['pending'] >= 0
                and r['done'] == (index == periods-1)
                and r['arrived']-r['completed'] == r['remaining'] >= 0
                and (r['remaining'] == r['outstanding_age_s'] == 0 if r['done']
                     else r['remaining'] == r['pending'] and r['tail_s'] == 0)
                and len(parts) == len(PARTS) and all(math.isfinite(x) and x >= -1.e-4 for x in parts)
                and equal(math.fsum(r['parts']), r['request_s'])
                and equal(total, r['cumulative_delay_s']+r['outstanding_age_s']),
                (path, index, 'population or area'))
        rows.append(Point(seed, index, n, r['request_s'], parts, r['pending'], pending, matrix))
        arrivals, completed, pending = r['arrived'], r['completed'], r['pending']
    require(len(rows) == periods and spec['decisions'] == (4 if fixed else periods)
            and arrivals == completed == spec['completed'] == spec['count'] == spec['n']
            and fingerprint.hexdigest() == spec['inputs'] and equal(total, spec['request_s'])
            and equal(total/arrivals, spec['mean_s'])
            and max(p.pending for p in rows) == spec['peak'] and sum(p.severe for p in rows) == spec['severe']
            and all(equal(math.fsum(p.parts[j] for p in rows), part) for j, part in enumerate(spec['parts']))
            and equal(math.fsum(p.parts[-1] for p in rows), spec['tail_s']), path)
    return rows


def aggregate(points):
    if not points:
        return None
    n = sum(p.n for p in points)
    cost = math.fsum(p.cost for p in points)
    return dict(periods=len(points), arrivals=n, request_s=cost, ms=1000*cost/n,
                **{key: 1000*math.fsum(p.parts[i] for p in points)/n for i, key in enumerate(PARTS)},
                severe=sum(p.severe for p in points), peak=max(p.pending for p in points),
                at_least_two_seconds=sum(p.cost >= 2*p.n for p in points),
                inherited_severe=sum(p.prior > 10_000 for p in points))


def outages(points):
    """Severe runs within one stream only. Settlement never counts as an observed recovery."""
    events = []
    for flag, it in groupby(points, key=lambda p: p.severe):
        if not flag:
            continue
        run = list(it)
        end = run[-1].index
        below = end+1 if end+1 < len(points) else None
        normal = next((p.index for p in points[end+1:] if p.normal), None)
        relapse = next((p.index for p in points[end+1:] if p.severe), None)
        events.append(dict(first=run[0].index, last=end, length=len(run),
                           peak=max(p.pending for p in run), first_nonsevere=below,
                           first_normal=normal, next_severe=relapse,
                           nonsevere_followup=(relapse if relapse is not None else len(points))-end-1,
                           unresolved_at_last_boundary=below is None))
    return dict(events=events, longest=max((e['length'] for e in events), default=0),
                last_boundary=points[-1].pending,
                trailing_normal=len(points)-1-max((p.index for p in points if not p.normal), default=-1))


def panel(source, train, tag, step, external):
    name = f'{tag}_{source}_{step:04d}'
    folder = ROOT/name
    raw = read(folder/'summary.json')
    meta = json.loads(raw)
    cfg = meta['config']
    mode = train['config']['mode']
    require(mode == MODE and meta.get('physical_mode',mode) == mode, (name,'physical mode mismatch'))
    require(meta['complete'] and cfg['command'] == 'evaluate188' and cfg['run'] == name
            and cfg['source'] == source and cfg['step'] == step and cfg['periods'] == PERIODS
            and cfg['modes'] == [mode] and cfg['seeds'] == list(SEEDS)
            and cfg['ablate'] == ('none' if tag in ('main', 'fixed') else tag)
            and cfg['fixed'] == (tag == 'fixed')
            and cfg['temp'] in (None, 1.) and meta['temperature'] == 1.
            and meta['variant'] == train['config']['variant'] and meta['training_version'] == train['version']
            and all(meta[key] == train[key] for key in VERSION_KEYS)
            and meta['weight'] == digest(read(ROOT/source/f'step_{step:04d}.pt')), name)
    flows = meta['flows']
    saved = [json.loads(line) for line in read(folder/'flows.jsonl').splitlines()]
    require([f['seed'] for f in flows] == list(SEEDS) and sorted(saved, key=lambda x:x['seed']) == flows,
            (name, 'incomplete or inconsistent flows'))
    observations = []
    detail = {}
    for spec in flows:
        require(spec['mode'] == mode, (name,'flow mode'))
        points = flow(folder, spec, PERIODS, external, cfg['fixed'])
        observations.extend(points)
        detail[str(spec['seed'])] = dict(inputs=spec['inputs'], sha256=spec['sha256'],
                                        totals=aggregate(points), recovery=outages(points))
    full, expected = aggregate(observations), meta['aggregate'][str(mode)]
    require(full['arrivals'] == expected['n'] == expected['count']
            and equal(full['request_s'], expected['request_s'])
            and math.isclose(full['ms'], expected['mean_s']*1000, rel_tol=3e-8)
            and all(equal(full[k], v) for k, v in zip(PARTS[:3], expected['parts_ms']))
            and full['severe'] == expected['severe'] and full['peak'] == expected['peak'], name)
    evidence = dict(source=source, step=step, intervention='fixed' if cfg['fixed'] else cfg['ablate'],
                    seed=train['config']['seed'],
                    weight=meta['weight'], summary_sha256=digest(raw), version=meta['training_version'],
                    all=full, by_flow=detail)
    return name, observations, evidence

def contrast(rows, denominator):
    if not rows:
        return None
    before, after = zip(*rows)
    base, candidate = aggregate(before), aggregate(after)
    require(base['arrivals'] == candidate['arrivals'], 'unequal population')
    n = base['arrivals']
    diff = [a.cost-b.cost for a,b in rows]
    positive = math.fsum(max(0., x) for x in diff)
    negative = math.fsum(min(0., x) for x in diff)
    require(equal(positive+negative, base['request_s']-candidate['request_s']), 'paired balance')
    return dict(periods=len(rows), arrivals=n, share_arrivals=n/denominator,
                reference=base, candidate=candidate, gain_ms=1000*(positive+negative)/n,
                gain_pct=100*(positive+negative)/base['request_s'],
                parts_gain_ms={k: base[k]-candidate[k] for k in PARTS},
                contributed_gain_ms=1000*(positive+negative)/denominator,
                contributed_better_ms=1000*positive/denominator,
                contributed_worse_ms=1000*negative/denominator,
                better_periods=sum(d>0 for d in diff), worse_periods=sum(d<0 for d in diff),
                ties=sum(d==0 for d in diff), better_fraction=sum(d>0 for d in diff)/len(rows),
                better_arrival_share=sum(p.n for p,d in zip(before, diff) if d>0)/n,
                median_period_gain_ms=median(1000*d/p.n for p,d in zip(before, diff)),
                severe_removed=sum(a.severe and not b.severe for a,b in rows),
                severe_added=sum(b.severe and not a.severe for a,b in rows),
                severe_both=sum(a.severe and b.severe for a,b in rows))


def extreme(pair, n):
    a, b = pair
    return dict(seed=a.seed, index=a.index, arrivals=a.n,
                reference_ms=a.ms, candidate_ms=b.ms, gain_ms=a.ms-b.ms,
                contributed_gain_ms=1000*(a.cost-b.cost)/n,
                parts_gain_ms={k: 1000*(x-y)/a.n for k,x,y in zip(PARTS, a.parts, b.parts)},
                reference_prior=a.prior, candidate_prior=b.prior,
                reference_pending=a.pending, candidate_pending=b.pending)


def compare(kind, ref, cand, panels):
    rows = list(zip(panels[ref], panels[cand], strict=True))
    require(all((a.seed,a.index,a.n) == (b.seed,b.index,b.n) for a,b in rows), (ref, cand))
    n = sum(a.n for a,b in rows)
    normal = [(a,b) for a,b in rows if a.normal and b.normal]
    if kind == 'dynamic_vs_fixed':
        require(all(a.deployment == b.deployment and equal(a.cost,b.cost)
                    and a.pending == b.pending for a,b in rows if a.index < 4),
                (ref, cand, 'fixed control prefix mismatch'))
    rest = [(a,b) for a,b in rows if not (a.normal and b.normal)]
    all_rows, common, excluded = (contrast(group, n) for group in (rows, normal, rest))
    require(equal(all_rows['gain_ms'], math.fsum(q['contributed_gain_ms']
                  for q in (common, excluded) if q)), (ref, cand, 'partition'))
    ranked = sorted(rows, key=lambda pair: abs(pair[0].cost-pair[1].cost), reverse=True)
    absolute = math.fsum(abs(a.cost-b.cost) for a,b in rows)
    largest = [extreme(pair,n) for pair in ranked[:5]]
    by_flow = {}
    for seed, group in groupby(rows, key=lambda pair:pair[0].seed):
        items = list(group)
        count = sum(a.n for a,b in items)
        by_flow[str(seed)] = dict(all=contrast(items, count),
                                 common_normal=contrast([(a,b) for a,b in items if a.normal and b.normal], count))
    severe = [(a,b) for a,b in rest if a.severe or b.severe]
    middle = [(a,b) for a,b in rest if not a.severe and not b.severe]
    return dict(kind=kind, reference=ref, candidate=cand, all=all_rows, common_normal=common,
                either_severe=contrast(severe,n), other_nonsevere=contrast(middle,n),
                other=excluded, by_flow=by_flow, largest_by_absolute_contribution=largest,
                largest_by_absolute_period_ms=extreme(max(rows,key=lambda ab:abs(ab[0].ms-ab[1].ms)),n),
                top5_net_contribution_ms=math.fsum(t['contributed_gain_ms'] for t in largest),
                top5_absolute_share=(math.fsum(abs(a.cost-b.cost) for a,b in ranked[:5])/absolute
                                     if absolute else None))


def stable_subset(names, panels):
    """Use the same interval set at every checkpoint to detect diagnostic sample drift."""
    mask = [all(p.normal for p in r)
            for r in zip(*(panels[s] for s in names), strict=True)]
    return dict(periods=sum(mask), by_panel={s: aggregate([p for p, keep in zip(panels[s], mask) if keep])
                                             for s in names})


def checkpoints(names, panels):
    """Follow the same (seed, index) across checkpoints, distinct from within-flow recovery."""
    points = list(zip(*(panels[s] for s in names), strict=True))
    changes = []
    for k in range(1, len(names)):
        removed = [seq for seq in points if seq[k-1].severe and not seq[k].severe]
        later = len(names)-1-k
        relapse = sum(any(p.severe for p in seq[k+1:]) for seq in removed)
        changes.append(dict(reference=names[k-1], candidate=names[k], removed=len(removed),
                            added=sum(not seq[k-1].severe and seq[k].severe for seq in points),
                            subsequent_checkpoints=later, returned_later=relapse if later else None,
                            stayed_nonsevere_later=len(removed)-relapse if later else None))
    return changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', nargs='+', choices=['G1','T1','G2','T2'], default=['G1','T1','G2','T2'])
    p.add_argument('--steps', type=int, nargs='+', choices=STEPS)
    p.add_argument('--limit', type=int, default=STEPS[-1], help='Use registered steps up to this update')
    p.add_argument('--ablations', action='store_true', help='Require all five G interventions, including fixed')
    p.add_argument('--tag', help='Optional suffix for a separate JSON output')
    args = p.parse_args()
    steps = sorted(args.steps) if args.steps else [k for k in STEPS if k <= args.limit]
    if not steps or steps[-1] > args.limit or args.limit > STEPS[-1]:
        p.error('Choose at least one registered checkpoint within --limit')
    args.steps = steps
    if len(set(steps)) != len(steps) or len(set(args.sources)) != len(args.sources):
        p.error('Duplicate source or checkpoint')
    if args.tag is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', args.tag):
        p.error('Use a short ASCII tag with letters, digits, underscores or hyphens')
    if args.ablations and (STEPS[-1] not in steps or not any(s.startswith('G') for s in args.sources)):
        p.error('--ablations requires a G source and update 2048')

    panels, proof, external, groups, train_seeds = {}, {}, {}, {}, {}
    pairs, missing = [], []
    physical = None

    def add(source, tag, step, train):
        name, observations, evidence = panel(source, train, tag, step, external)
        panels[name], proof[name] = observations, evidence
        print(name, 'ms', round(evidence['all']['ms'], 4), 'severe', evidence['all']['severe'], flush=True)
        return name

    for source in args.sources:
        train = json.loads(read(ROOT/source/'run.json'))
        cfg = train['config']
        require(cfg['command'] == 'train188' and cfg['run'] == source and train['init'] == 'random'
                and cfg['mode'] == MODE and train.get('physical_mode', MODE) == MODE
                and train.get('rng_experiment', 188) == 188 and cfg['updates'] == STEPS[-1]
                and cfg['seed'] == 188000+int(source[1])
                and cfg['variant'] == ('graph' if source[0] == 'G' else 'pair')
                and cfg['seed'] == train_seeds.setdefault(source[1], cfg['seed']), source)
        identity = {k:train[k] for k in VERSION_KEYS}
        identity['mode'] = MODE
        if physical is None:
            physical = identity
        require(physical == identity, 'different runtime or physical inputs')
        names = groups[source] = [add(source, 'main', step, train) for step in steps]
        pairs.extend(('later_checkpoint', a, b) for a,b in combinations(names,2))
        if source.startswith('G') and STEPS[-1] in steps:
            for tag in TAGS:
                step = 0 if tag == 'uniform' else STEPS[-1]
                expected = f'{tag}_{source}_{step:04d}'
                if not (ROOT/expected/'summary.json').is_file():
                    missing.append(expected)
                    continue
                ref = add(source, tag, step, train)
                kind = 'dynamic_vs_fixed' if tag == 'fixed' else 'full_vs_intervention'
                pairs.append((kind, ref, names[-1]))
    require(len(set(train_seeds.values())) == len(train_seeds), 'duplicated training seeds')
    if args.ablations:
        require(not missing, f'missing interventions: {missing}')
    for i in ('1', '2'):
        if 'G'+i in groups and 'T'+i in groups:
            pairs.extend(('graph_vs_pair', a, b) for a,b in zip(groups['T'+i], groups['G'+i]))
    main_names = [name for names in groups.values() for name in names]
    comparisons = [compare(kind,a,b,panels) for kind,a,b in pairs]
    notes = dict(
        scope='REBUILD188 mode 14, frozen 168-period flows with natural settlement. Only external inputs are '
              'matched. Internal state and prior backlog evolve separately after deployment.',
        cost='Only full flows yield mean end-to-end latency. Other partitions use residence charged '
             'in the selected periods divided by new arrivals in them. Requests may span periods.',
        parts='CPU + wire + access = total. Excess under sharing is included in CPU and wire before '
              'settlement. Tail is already included in the components. Do not add these twice.',
        decomposition='Other = either_severe + other_nonsevere. Compare contributions on all arrivals.',
        gain='Positive = reference minus candidate. gain_pct uses reference cost. better_fraction '
             'counts strict period wins. Contributions divide by all arrivals of the parent comparison.',
        normal='Both pre-drain boundary populations <= 300 and both costs < 2 seconds per new '
               'arrival. Null means empty subset. A severe boundary separately means > 10,000 pending.',
        recovery='Indices start at zero. Severe means >10,000 pending before settlement. Nonsevere '
                 'does not imply an empty queue. Missing follow-up is censored. Settlement alone is not recovery.',
        persistence='Fixed normal masks use the intersection across the indicated main checkpoints. '
                    'Severe transitions follow each (seed, period) over selected checkpoints, distinct '
                    'from recovery within a stream. Periods are not independent replicates.',
        interventions='Uniform uses the initial checkpoint. Other interventions use the final checkpoint. '
                      'Fixed holds deployment four through the end of each stream. Its comparison measures '
                      'the cost of holding that particular matrix, not the best possible static policy.')
    report = dict(config=vars(args), script_sha256=digest(Path(__file__).read_bytes()), physical=physical,
                  matched_periods=len(external), panels=proof, missing_interventions=missing,
                  comparisons=comparisons, normal_across_steps={s:stable_subset(v,panels) for s,v in groups.items()},
                  severe_transitions={s:checkpoints(v,panels) for s,v in groups.items()},
                  normal_across_all_main=stable_subset(main_names,panels),
                  notes=notes)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    suffix = '_'.join([*args.sources, *(str(k) for k in steps)])
    if args.ablations:
        suffix += '_ablations'
    if args.tag:
        suffix += '_'+args.tag
    path = ROOT/f'paired_{suffix}.json'
    with path.open('x', encoding='utf8') as f:
        f.write(text+'\n')
    print(path)
    if missing:
        print('Unavailable interventions:', ', '.join(missing))


if __name__ == '__main__':
    main()
