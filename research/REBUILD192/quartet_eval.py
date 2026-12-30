"""Read-only H10 development comparison up to a registered common endpoint.

python -B -m research.REBUILD192.quartet_eval --through 48 --out quartet_eval_0048

Only the new report directory is written. No checkpoint deserialization,
training, policy draws, physical replay or calls to quartet_check.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import time

from . import quartet_panels as qp, duration
from .paired_runs import TAIL, digest, folder, percentile, physical, read, require
from .panels import ROOT, sha
import numpy as np


H10, EXT = qp.SOURCE, qp.REFERENCE
EP = qp.ep
DAYS = (19401000, 19401100)
LONG = 19401200
GRIDS = {**{i: (12, 12, duration.SHORT) for i in DAYS}, LONG: (8, 336, duration.LONG)}
DRAWS = 4000
END, WINDOW = 1536, 384


def registration(source, through):
    require(source in (H10, EXT) and through in duration.LONG and qp.SHORT == duration.SHORT
            and qp.LONG == duration.LONG == (48, 512, 1000, END)
            and (duration.BOOTSTRAP_SEED, duration.WINDOW, duration.LIMIT, duration.BAND)
            == (192941, WINDOW, 1000, .02), 'unregistered endpoint or timing rules')
    jobs = [j for j in (qp.plan() if source == H10 else EP.plan(EXT)) if j['update'] <= through]
    expected = {(k, u) for k, (_, _, grid) in GRIDS.items() for u in grid if u <= through}
    points = []
    for j in jobs:
        k, u = j['first'], j['update']
        n, steps, _ = GRIDS[k]
        at = {48: [0, 8, 24, 48], 1000: [992, 1000]}.get(u, [u]) if k != LONG else [u]
        require((j['name'], j['src'], j['systems'], j['steps'], j['at']) ==
                (f'{source}_dev_{k}_{u}', source, n, steps, at), 'unregistered bundle')
        points.extend((k, v) for v in at)
    require(set(points) == expected and len(points) == len(expected), 'missing or duplicated panel')
    return jobs


def scripts():
    rev = EP.git('rev-parse', 'HEAD').decode().strip()
    result = qp.script_hashes(rev)
    for name in ('quartet_eval.py', 'duration.py', 'compatibility.py', 'H10.md', 'EXTENDED.md'):
        rel = 'research/REBUILD192/'+name
        result[rel] = sha(ROOT/rel)
        require(result[rel] == qp.tracked(rev, rel), 'uncommitted audit dependency '+rel)
    return dict(revision=rev, hashes=result, dll_sha=EP.DLL_SHA, lock=EP.LOCK)


def summarize(rows):
    require(rows, 'empty panel')
    return dict(**duration.point(rows), systems=len(rows),
                negative_area_s=-math.fsum(r['total'] for r in rows),
                long=sum(r['drain_s'] > 900 for r in rows),
                unstable=sum(not r['stable'] for r in rows),
                stable_systems=[r['index'] for r in rows if r['stable']])


def matches(base, trial):
    require(len(base) == len({r['index'] for r in base}), 'duplicate system')
    fields = ('index', 'steps', 'seed', 'nodes', 'hash', 'requests', 'history_sha', 'opening_sha')
    for a, b in zip(base, trial, strict=True):
        require(all(a[k] == b[k] for k in fields), 'unpaired external source')


def effect(pairs, expected, stable=False):
    """Positive gain is lower H10 cost. Resample one complete system per draw slot."""
    sub = [(a, b) for a, b in pairs if not stable or (a['stable'] and b['stable'])]
    n = len(sub)
    enough = 2*n >= expected if stable else n == expected
    if not n:
        return dict(systems=0, ids=[], enough=False, criteria=None, supported=None)
    rel = duration.relative(sub, DRAWS)
    gain, ci = {}, {}
    for k in ('weighted', 'median', 'median_pair'):
        interval = rel[k]['paired_95']
        ci[k] = [-interval[1], -interval[0]] if interval is not None else None
        gain[k] = -rel[k]['change']
    a, b = (summarize(rows) for rows in zip(*sub, strict=True))
    criteria = dict(weighted_10=gain['weighted'] >= .10-1.e-14,
                    median_10=gain['median'] >= .10-1.e-14,
                    majority=rel['improved']*2 > n,
                    interval_positive=ci['weighted'] is not None and ci['weighted'][0] > 0,
                    severe_nonincrease=b['severe'] <= a['severe'], long_nonincrease=b['long'] <= a['long'])
    return dict(systems=n, ids=[a['index'] for a, _ in sub], requests=rel['requests'],
                wins=rel['improved'], ties=sum(x['delay'] == y['delay'] for x, y in sub),
                reference=a, quartet=b, gain=gain, paired_95=ci, enough=enough, criteria=criteria,
                supported=all(criteria.values()) if enough else None)


def compare(k, u, base, trial):
    matches(base, trial)
    n = GRIDS[k][0]
    require([x['index'] for x in base] == list(range(k, k+n)), 'missing panel systems')
    pairs = list(zip(base, trial, strict=True))
    all_rows, both = effect(pairs, n), effect(pairs, n, True)
    return dict(first=k, checkpoint=u, all=all_rows, both_stable=both,
                new_severe=[a['index'] for a, b in pairs if a['backlog'] <= 10000 < b['backlog']],
                new_long=[a['index'] for a, b in pairs if a['drain_s'] <= 900 < b['drain_s']],
                paired_gate=all_rows['supported'] and both['supported'],
                no_failure=all_rows['quartet']['stable'])


def measure(row, path, external):
    """The queue already reconciled every STOP, matrix, inventory and component cost."""
    require(external[:2] == [row['hash'], row['requests']], 'request fingerprint')
    n, t, spread = row['nodes'], row['steps'], row['max_logit_spread']
    with np.load(path, allow_pickle=False) as z:
        lp, count, paths, hist = (z[k] for k in ('logp', 'count', 'paths', 'hist'))
        require(count.dtype.kind in 'iu' and paths.dtype.kind in 'iu' and lp.dtype.kind == 'f'
                and lp.shape == paths.shape == (count.sum(),) and count.shape == (t,)
                and np.all((count >= 23) & (count <= 22*n+1))
                and np.isfinite(lp).all() and np.all(lp <= 1.e-10)
                and 0 <= spread < math.inf and 0 <= row['forced'] <= t
                and row['exp_underflow'] >= 0, 'invalid deployment probabilities or counts')
        # With at most D+1-k remaining labels, every legal log mass is bounded
        # below by -spread-log(D+1-k). A zero STOP logp does not imply forced STOP.
        ends = np.cumsum(count, dtype=np.int64)
        position = np.arange(len(paths))-np.repeat(ends-count, count.astype(np.int64))
        require(np.all(lp >= -spread-np.log(22*n+1-position)-1.e-7)
                and np.count_nonzero(lp[ends-1] == 0) >= row['forced'], 'impossible log mass')
        rates, ids, market = (z[k] for k in ('rates', 'indices', 'market'))
        obs = row['observations']
        address = f"192-v1/dev/{row['index']}/past_counts".encode()
        rng = np.random.default_rng(int.from_bytes(bytes.fromhex(digest(address))[:8], 'little'))
        expected = rng.choice(obs, min(32, obs), replace=False) if obs else np.empty(0, dtype=np.int64)
        require(rates.shape == (t, 32, 8) and (rates >= 0).all() and ids.dtype.kind in 'iu'
                and np.array_equal(ids, expected) and market.shape == (max(1, len(ids)), 8)
                and (market >= 0).all() and np.allclose(market.mean(0), rates[0].sum(0),
                                                       rtol=1.e-12, atol=1.e-13), 'cold observations')
        frames = z['frames']
        require(np.array_equal(np.diff(np.r_[0., frames[:, 19]])[:-1], np.full(8*t-1, 900.))
                and hist.dtype.kind in 'iu' and int(hist.sum()) == row['requests'], 'duration or tail')
        drain = row['elapsed_physical']-t*7200
        require(drain >= 0, 'truncated time')
        r = {k: row[k] for k in ('index', 'seed', 'nodes', 'steps', 'hash', 'requests', 'total', 'delay',
             'maximum', 'backlog', 'copies', 'forced', 'exp_underflow', 'max_logit_spread',
             'integration_error', *TAIL)}
        r.update(history_sha=external[2], opening_sha=external[3], paths_sha=digest(paths.tobytes()),
                 lp_sha=digest(lp.tobytes()), decisions=len(lp), min_logp=float(lp.min()),
                 drain_s=drain, severe=int(row['backlog'] > 10000), stable=row['backlog'] <= 10000
                 and drain <= 900, severe_frames=int((frames[:, 4] > 10000).sum()))
    return r, hist.astype(np.int64)


def panel_points(job, receipt):
    path, src, k = folder(job['name']), job['src'], job['first']
    rows = {u: [] for u in job['at']}
    hist = {u: np.zeros(32768, np.int64) for u in job['at']}
    for i in range(k, k+job['systems']):
        data = read(path/f'{i}.json')
        for u in job['at']:
            tag = f'{src}-{u}-base'
            row, = data[tag]
            item, mass = measure(row, path/f'{i}_{tag}_0.npz', receipt['external'][str(i)])
            rows[u].append(item)
            hist[u] += mass
    for u, rr in rows.items():
        stats = summarize(rr)
        stats.update({name: percentile(hist[u], p) for name, p in TAIL.items()})
        stats.update(severe_frames=sum(r['severe_frames'] for r in rr),
                     exp_underflow=sum(r['exp_underflow'] for r in rr),
                     path_decisions=sum(r['decisions'] for r in rr))
        yield u, dict(rows=rr, stats=stats, run=job['name'], sha=receipt['sha'])


def verify_receipt(result, event, source):
    """Recompute the frozen receipt, never double-read the full archive via complete()."""
    if event is None:
        require(source == EXT, 'missing H10 receipt')
        return
    require(event['event'] in ('finished', 'checked') and
            all(event[k] == v for k, v in result.items() if k != 'reference'),
            'changed panel evidence')
    if event.get('reference') is not None:
        require(event['reference'] == result['reference'], 'changed baseline receipt')


def inventory(source, through):
    jobs = registration(source, through)
    queue = qp if source == H10 else EP
    train, stamp = queue.training_source(source)
    directory = folder('queue_'+source)
    plan = EP.pending_json(directory/'plan.json')
    if plan is not None:
        registered = list(queue.plan(source))
        # The machine running this audit may use another absolute interpreter path.
        comparable = [dict(j, cmd=[ref['cmd'][0], *j['cmd'][1:]])
                      for j, ref in zip(plan['jobs'], registered, strict=True)]
        require(plan['source'] == source and comparable == registered and plan['training'] == stamp
                and plan['training_revision'] == train['revision'] and plan['dll_sha256'] == EP.DLL_SHA
                and plan['locked'] == EP.LOCK and plan['script'] == sha(Path(queue.__file__)),
                'unregistered queue or changed source')
        if source == H10:
            require(plan['scripts'] == qp.script_hashes(plan['revision'])
                    and plan['quartet_sha'] == train['hashes']['quartet192.py'], 'queue scripts')
    event_path = directory/'events.jsonl'
    raw = event_path.read_bytes() if event_path.is_file() else b''
    panels = {k: {} for k in GRIDS}
    origins, pending, external = {}, [], {}
    for j in jobs:
        name, k = j['name'], j['first']
        event = EP.last_event(raw, name)
        if (event is None and (source == H10 or EP.pending_json(folder(name)/'summary.json') is None)
                or event is not None and event['event'] not in ('finished', 'checked')):
            pending.append(name)
            continue
        result = queue.check(j, train)
        verify_receipt(result, event, source)
        meta = read(folder(name)/'run.json')
        origins[name] = dict(revision=meta['revision'], argv=meta['argv'][1:], files=result['files'],
                             seconds=result['seconds'], stored_receipt=event is not None)
        for u, point in panel_points(j, result):
            for r in point['rows']:
                identity = [r[f] for f in ('steps', 'seed', 'nodes', 'hash', 'requests',
                                           'history_sha', 'opening_sha')]
                require(external.setdefault(r['index'], identity) == identity, 'dev input drift')
            panels[k][u] = point
    plan_sha = sha(directory/'plan.json') if plan is not None else None
    closed = EP.pending_json(directory/'finished.json') if source == H10 and through == END else None
    if closed and not pending:
        require(closed['count'] == len(jobs) and closed['events'] == digest(raw)
                and closed['plan'] == plan_sha, 'closing receipt')
    require(stamp == sha(folder(source)/'run.json'), 'training manifest changed')
    protocol = 'research/REBUILD192/'+('H10.md' if source == H10 else 'EXTENDED.md')
    proof = dict(run_sha=stamp, revision=train['revision'], argv=train['argv'][1:],
                 protocol=protocol, launch_protocol_sha=qp.tracked(train['revision'], protocol),
                 physical=physical(train), plan_sha=plan_sha, events_snapshot_sha=digest(raw),
                 closed=closed, pending=pending, origins=origins, external=external)
    return panels, proof


def fit_interval(rows, first, last):
    selected = rows[4*(first-1):4*last]
    if not selected:
        return None
    risky = [r for r in selected if r['backlog'] > 10000 or r['elapsed_physical'] > 87300]
    total = math.fsum(r['total'] for r in selected)
    n = sum(r['requests'] for r in selected)
    return dict(first=first, last=last, episodes=len(selected), systems=len({r['index'] for r in selected}),
                requests_executed=n, weighted_s=total/n, negative_area_s=-total,
                peak=max(r['backlog'] for r in selected), drain_s=max(
                    r['elapsed_physical']-86400 for r in selected),
                severe=sum(r['backlog'] > 10000 for r in selected),
                long=sum(r['elapsed_physical'] > 87300 for r in selected),
                failures=len(risky), failed_systems=len({r['index'] for r in risky}),
                failed_area_fraction=math.fsum(r['total'] for r in risky)/total)


def training(source, through):
    """Lightweight JSON clock and risk audit. quartet_check verifies actual vectors separately."""
    path = folder(source)
    def prefix(name, n):
        if not (path/name).is_file():
            return []
        with (path/name).open('rb') as f:
            lines = list(itertools.islice(f, n))
        if lines and not lines[-1].endswith(b'\n'):
            lines.pop()
        return lines
    updates = prefix('updates.jsonl', through)
    n = len(updates)
    if n == 0:
        return dict(updates=0, actual=[0], failures=[], intervals={}), []
    episodes = prefix('episodes.jsonl', 4*n)
    require(len(episodes) == 4*n, 'missing committed fit arms')
    log, tape = b''.join(updates), b''.join(episodes)
    if source == H10:
        require(qp.committed(log, tape, n) is not None, 'uncommitted quartet prefix')
    else:
        require(EP.committed(log, n), 'uncommitted extension prefix')
    actual, failures, systems, rows = [0], [], [], list(map(json.loads, episodes))
    replay_error = 0.
    for i, line in enumerate(updates, 1):
        r = json.loads(line)
        require(math.isclose(r['delta'], .04*r['direction_norm'], rel_tol=1.e-8, abs_tol=1.e-12),
                'logged direction versus applied update')
        replay_error = max(replay_error, *(x['max_error'] for x in r['pair']))
        actual.append(actual[-1]+int(r['delta'] > 0))
        cases = rows[4*i-4:4*i]
        for j, e in enumerate(cases):
            system = 0 if source == H10 else j//2
            arm = j if source == H10 else j%2
            key = f"192-v1/fit/{qp.SEED}/{('estate', i, system)}".encode()
            index = int.from_bytes(bytes.fromhex(digest(key))[:8], 'little')
            require((e['update'], e['arm'], e['index'], e['steps'], e['split'], e['seed']) ==
                    (i, arm, index, 12, 'fit', qp.SEED) and 86400 <= e['elapsed_physical'] < math.inf
                    and e['requests'] > 0 and 0 < e['total'] < math.inf and math.isclose(
                        e['total']/e['requests'], e['delay']), 'fit chronology, count or settlement')
            witness = (index, e['hash'], e['requests'], e['nodes'])
            if arm == 0:
                systems.append(witness)
            require(witness == systems[-1], 'different external inputs within fit system')
            drain = e['elapsed_physical']-86400
            if e['backlog'] > 10000 or drain > 900:
                failures.append(dict(update=i, policy=i-1, index=index, arm=arm,
                                     backlog=e['backlog'], drain_s=drain))
    require(len({s[0] for s in systems}) == len(systems), 'fit system reused')
    intervals = {f'{a}_{b}': fit_interval(rows, a, min(n, b))
                 for a, b in ((1, 1080), (1081, 1136), (1137, END), (1153, END))}
    return dict(updates=n, actual=actual, nonzero=actual[-1], systems=len(systems),
                unique_source_requests=sum(s[2] for s in systems), failures=failures,
                intervals=intervals, cumulative=fit_interval(rows, 1, n),
                updates_sha=digest(log), episodes_sha=digest(tape), replay_max_error=replay_error), systems


def timeline(panels, actual, complete):
    """Apply the existing H3 daily timing rule and the common H10 retention window."""
    daily, pairs = {}, {}
    for k, panel in panels.items():
        comparisons = {}
        for a, b in itertools.combinations(sorted(panel), 2):
            x, y = panel[a]['rows'], panel[b]['rows']
            matches(x, y)
            comparisons[a, b] = duration.contrast(x, y, DRAWS)
        pairs[k] = comparisons
        if k in DAYS:
            daily[k] = duration.timing({u: p['stats'] for u, p in panel.items()}, comparisons, actual)
    anchor = None
    for u in duration.LONG:
        if any(u not in panels[k] for k in GRIDS):
            break
        if all(panels[k][u]['stats']['stable'] for k in GRIDS):
            anchor = u
            break
    by_panel, hits, repeated, unstable = {}, [], [], []
    for k, panel in panels.items():
        after, regressions, prior = {}, [], []
        prev_hit = False
        for u, v in itertools.pairwise(GRIDS[k][2]):
            if anchor is None or u < anchor or (u, v) not in pairs[k]:
                continue
            hit = pairs[k][u, v]['regression']
            if hit:
                if not prev_hit:
                    regressions.append([])
                regressions[-1].append([u, v])
            prev_hit = hit
        if len(regressions) > 1:
            repeated.append(k)
        for u, p in sorted(panel.items()):
            if not p['stats']['stable']:
                unstable.append([k, u])
            if anchor is None:
                continue
            if u < anchor and END in panel and p['stats']['stable'] and not pairs[k][u, END]['clearly_better']:
                prior.append(u)
            if u <= anchor:
                continue
            c = pairs[k][anchor, u]['all']
            ci = c['weighted']['paired_95']
            ok = p['stats']['stable'] and c['improved']*2 > c['systems'] and ci is not None and ci[1] < 0
            after[u] = dict(supported=ok, material=ok and all(c[m]['change'] <= -.10+1.e-14
                for m in ('weighted', 'median')), change=c)
        by_panel[k] = dict(after=after, regressions=regressions, earlier_not_exceeded=prior,
                           contrast_512_1536=pairs[k].get((512, END)),
                           adjacent=[dict(before=u, after=v, change=pairs[k][u, v]['all'])
                                     for u, v in itertools.pairwise(GRIDS[k][2]) if (u, v) in pairs[k]])
    for u in duration.LONG:
        if all(by_panel[k]['after'].get(u, {}).get('material') for k in GRIDS):
            hits.append(u)
    first = hits[0] if hits else None
    lost, below = [], []
    if first is not None:
        for k, item in by_panel.items():
            for v, stats in item['after'].items():
                if v > first and not stats['supported']:
                    lost.append([k, v])
                if v > first and not stats['material']:
                    below.append([k, v])
    span = actual[-1]-actual[first] if first is not None else None
    retained = bool(END in hits and not lost and span >= WINDOW and not any(
        item['earlier_not_exceeded'] for item in by_panel.values())) if complete else None
    return dict(anchor=anchor, daily=daily, unstable=unstable, common_material=hits,
                after_anchor_relapse=[[k, u] for k, u in unstable if anchor is not None and u > anchor],
                elapsed_actual_since_first_gain=span, lost=lost, below_ten=below, retained=retained,
                repeated=repeated, by_panel=by_panel)


def decision(through, points, fits, receipts):
    joined = []
    for k in GRIDS:
        ref, test = points[EXT][k], points[H10][k]
        for u in sorted(ref.keys() & test.keys()):
            a, b = ref[u]['rows'], test[u]['rows']
            if u == 0:
                require(all(all(r[s] == t[s] for s in ('paths_sha', 'lp_sha', 'total'))
                            for r, t in zip(a, b, strict=True)), 'different initial policy execution')
            joined.append(compare(k, u, a, b))
    expected = {(k, u) for k, (_, _, grid) in GRIDS.items() for u in grid if u <= through}
    paired = {(p['first'], p['checkpoint']) for p in joined}
    complete = (paired == expected and all(r['updates'] == through for r in fits.values())
                and all(not v['pending'] for v in receipts.values()) and receipts[H10]['plan_sha'] is not None)
    full = complete and through == END and receipts[H10]['closed'] is not None
    fit = fits[H10]
    actual = fit['actual']
    require(all(u < len(actual) for v in points[H10].values() for u in v), 'missing training clock')
    trend = timeline(points[H10], actual, full)
    end = [item for item in joined if item['checkpoint'] == through]
    endpoint = (all(p['paired_gate'] is True and p['no_failure'] for p in end)
                if len(end) == 3 else None)
    criteria = None
    if full:
        start = max(i for i, c in enumerate(actual) if c <= actual[-1]-WINDOW) if actual[-1] >= WINDOW else 0
        criteria = dict(actual_budget=actual[-1] == END, endpoint=endpoint,
            last_384_batches_fit=not any(r['update'] > END-WINDOW for r in fit['failures']),
            last_384_actual_fit=not any(r['update'] > start for r in fit['failures']),
            last_384_actual_dev=not any(u >= start for _, u in trend['unstable']),
            no_recurrence=trend['anchor'] is not None and not trend['after_anchor_relapse'],
            no_repeated_regression=not trend['repeated'], retention=trend['retained'],
            timing=all(r['status'] == 'supported_on_grid' for r in trend['daily'].values()))
    status = ('incomplete' if not complete or (through == END and not full) else
              'interim_only' if not full else
              'development_panel_conditions_only' if all(criteria.values()) else 'not_established')
    return dict(status=status, complete=full, prefix_complete=complete,
                missing=sorted(expected-paired), criteria=criteria, formal_acceptance=None,
                endpoint_conditions=endpoint, trend=trend, comparison=joined,
                distinct_paired_systems=len({i for p in joined for i in p['all']['ids']}),
                paired_system_checkpoints=sum(p['all']['systems'] for p in joined))


def main(argv=None):
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--through', type=int, required=True, choices=duration.LONG)
    cli.add_argument('--out', required=True)
    args = cli.parse_args(argv)
    out = folder(args.out)
    require(Path.cwd() == ROOT and not out.exists(), 'root and unused output directory required')
    start = time.monotonic()
    active = scripts()
    n = args.through
    points, fits, receipts, sources = {}, {}, {}, {}
    for src in (H10, EXT):
        points[src], receipts[src] = inventory(src, n)
        fits[src], sources[src] = training(src, n)
    require(receipts[H10]['physical'] == receipts[EXT]['physical'], 'changed physical implementation')
    shared = min(fits[src]['updates'] for src in (H10, EXT))
    require(sources[H10][:shared] == sources[EXT][:2*shared:2], 'shared fit source mismatch')
    if receipts[H10]['closed'] is not None and not receipts[H10]['pending']:
        closed = receipts[H10]['closed']['ledger']
        require(all(closed[k] == fits[H10][k] for k in
                    ('systems', 'updates', 'nonzero', 'updates_sha', 'episodes_sha')), 'changed fit ledger')
    for i in receipts[H10]['external'].keys() & receipts[EXT]['external'].keys():
        require(receipts[H10]['external'][i] == receipts[EXT]['external'][i], 'changed dev inputs')
    report = decision(n, points, fits, receipts)
    require(all(sha(ROOT/k) == v for k, v in active['hashes'].items()), 'changed audit source')
    report.update(through=n, scripts=active, receipts=receipts, fit=fits, shared_fit_systems=shared,
        seed=duration.BOOTSTRAP_SEED, draws=DRAWS, wall_before_export_s=time.monotonic()-start,
        notes=[
            'Development only. Positive paired gain is 1 minus H10 over ext_full_1. Temporal change is later over earlier minus one.',
            'Pointwise 95% intervals resample systems, not requests, checkpoints, arms or individual matchings.',
            'Both stable requires both outcomes to have peak frame-end backlog <=10000 and settlement <=900s. This subset is post-outcome.',
            'Full horizon, all settled requests. Risk changes are numbers of systems. Failed systems remain in the primary endpoints.',
            'No timing claim from an incomplete grid. The training clock is logged nonzero displacement, subject to quartet_check.',
            'Stored paths, log-probability bounds and first-step replay diagnostics checked. Warm prefixes lack archived full pre-action masks and features.',
            'This does not independently replay warm decisions or verify gradient influence and future gains of extreme episodes.'])
    out.mkdir()
    with (out/'panels.jsonl').open('x', encoding='utf8') as stream:
        for src, panels in points.items():
            for k, panel in panels.items():
                for u, p in sorted(panel.items()):
                    print(json.dumps(dict(source=src, first=k, checkpoint=u, **p), allow_nan=False), file=stream)
    report['panels_sha256'] = sha(out/'panels.jsonl')
    EP.put(out/'report.json', report)
    print(out, report['status'], report['distinct_paired_systems'], 'distinct dev systems')


if __name__ == '__main__':
    main()
