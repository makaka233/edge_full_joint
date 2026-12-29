"""REBUILD192 offline audit of joint request costs. No engine, model or torch import."""
import argparse
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD192'
HORIZON = 86400
THRESHOLDS = (7200, HORIZON)
BINS = 32768
LOW = np.exp2(np.arange(BINS)/512.-24)*(1.-1.e-12)
HIGH = np.exp2((np.arange(BINS)+1)/512.-24)*(1.+1.e-12)
LOW[0] = 0.
PRESSURE_FILES = {'run.json', 'episodes.jsonl', 'updates.jsonl', 'geometry.jsonl',
                  'checkpoints.json', 'summary.json'}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def checked(name):
    require(name.isidentifier() and (BASE/name).resolve().parent == BASE.resolve(), 'directory')
    return BASE/name


def digest(data):
    return sha256(data).hexdigest()


def encode(item):
    return json.dumps(item, ensure_ascii=False, allow_nan=False, default=lambda x: x.item())


def save(path, value, lines=False):
    with path.open('xb') as f:
        if lines:
            for row in value:
                f.write((encode(row)+'\n').encode())
        else:
            f.write((encode(value)+'\n').encode())
    return digest(path.read_bytes())


def ratio(n, d):
    return n/d if d else None


def tail_bounds(hist, n, area, maximum):
    """Strict latency > q. Conservative across boundary bins and complement."""
    h = np.asarray(hist)
    require(h.shape == (BINS,) and h.dtype.kind in 'iu' and (h >= 0).all() and
            int(h.sum()) == n and not h[-1], 'histogram or terminal bin')
    # A nonempty clipped last bin is rejected, never treated as having a finite upper edge.
    active = np.flatnonzero(h)
    lo, hi, w = LOW[active], HIGH[active], h[active].astype(float)
    err = 1.e-8*area+1.e-6
    require(n > 0 and lo[-1] <= maximum <= hi[-1] and
            w@lo-err <= area <= w@hi+err, 'histogram area or maximum')
    result = {}
    for q in THRESHOLDS:
        if maximum <= q:
            result[str(q)] = dict(requests=[0, 0], area_s=[0., 0.])
            continue
        sure, possible = lo > q, hi > q
        low = max(0., w[sure]@lo[sure]-err,
                  area-err-w[~sure]@np.minimum(hi[~sure], q))
        high = min(area, w[possible]@hi[possible]+err, area+err-w[~possible]@lo[~possible])
        require(0 <= low <= high and possible.any(), 'tail accounting')
        result[str(q)] = dict(requests=[int(w[sure].sum()), int(w[possible].sum())],
                              area_s=[float(low), float(high)])
    return result


def drain_bounds(area, seconds, active, last=None, peak=None):
    """The last 900 s frame alone contains both open input and settlement."""
    require(area >= 0 and seconds >= 0 and active >= 0 and (last is None) == (peak is None),
            'drain inventory')
    low, high = 0., min(area, seconds*active)
    if last is not None:
        err = 2.e-8*area+1.e-5
        require(0 <= last <= area+err and active <= peak, 'last frame')
        low, high = max(0., last-900*peak-err), min(high, last+err)
    require(low <= high, 'empty drain interval')
    return [float(low), float(high)]


def check_record(r):
    a, n, d = r['total'], r['requests'], r['delay']
    require(n > 0 and a > 0 and 0 <= d <= r['maximum'] and r['steps'] == 12 and
            0 <= r['drain'] <= r['backlog'] <= r['peak'] <= n and
            math.isclose(a/n, d, rel_tol=1.e-10) and r['raw_return'] == -d and
            math.isclose(r['reward'], -d/(1.+d), rel_tol=1.e-12), 'episode or display')
    require(r['elapsed_physical'] >= HORIZON, 'truncated episode')


def scan_episode(run, r, full):
    check_record(r)
    a, n, active = r['total'], r['requests'], r['drain']
    seconds = r['elapsed_physical']-HORIZON
    file = run/f"e{r['update']:05d}_{r['index']}_{r['arm']}.npz"
    require(file.is_file(), f'missing {file}')
    detail = full or seconds > 900 or min(a, active*seconds) >= 1.e5
    tail = {str(q): dict(requests=[0, 0], area_s=[0., 0.]) for q in THRESHOLDS}
    sha = last = peak = None
    if detail or r['maximum'] > min(THRESHOLDS):
        data = file.read_bytes()
        sha = digest(data)
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            f = z['frames']
            require(f.shape == (96, 24) and np.isfinite(f).all() and
                    f[-1, 18] == HORIZON and f[-1, 19] == r['elapsed_physical'] and
                    f[-1, 4] == active and f[-1, 23] == 0 and
                    f[:, 0].sum() == f[:, 1].sum() == n and
                    f[:, 4].max() == r['backlog'] and f[:, 17].max() == r['maximum'] and
                    np.allclose([f[-1, 20], f[-1, 21], f[:, 3].sum()], a, rtol=2.e-8),
                    f'frame ledger {file}')
            tail = tail_bounds(z['hist'], n, a, r['maximum'])
            if detail:
                last, peak = map(float, f[-1, [3, 5]])
    return dict(update=r['update'], system=r['index'], arm=r['arm'], hash=r['hash'], file=file.name,
                sha256=sha, requests=n, area_s=a, delay_s=r['delay'], maximum_s=r['maximum'],
                reward=r['reward'], raw_return=r['raw_return'], peak_boundary=r['backlog'],
                active=active, drain_s=seconds, final_frame_area_s=last, final_frame_peak=peak,
                drain_area_s=drain_bounds(a, seconds, active, last, peak), tails=tail)


def interval_sum(items):
    left, right = zip(*items, strict=True)
    return [math.fsum(left), math.fsum(right)]


def episode_summary(rows):
    total = math.fsum(e['area_s'] for e in rows)
    n = sum(e['requests'] for e in rows)
    drain = interval_sum(e['drain_area_s'] for e in rows)
    pre = {}
    cohorts = {}
    for name, select in [('severe', lambda e: e['peak_boundary'] > 10000),
                         ('other', lambda e: e['peak_boundary'] <= 10000),
                         ('long_drain', lambda e: e['drain_s'] > 900)]:
        part = [e for e in rows if select(e)]
        area = math.fsum(e['area_s'] for e in part)
        lo, hi = (math.fsum(e['drain_area_s'][j] for e in part) for j in (0, 1))
        pre[name] = [max(0., area-hi), max(0., area-lo)]
        cohorts[name] = dict(episodes=len(part), requests=sum(e['requests'] for e in part),
            area_s=area, area_share=area/total, open_area_s=pre[name],
            absolute_display=math.fsum(abs(e['reward']) for e in part),
            absolute_raw_return=math.fsum(abs(e['raw_return']) for e in part))
    for row in cohorts.values():
        row['request_share'] = row['requests']/n
        row['display_share'] = row['absolute_display']/math.fsum(abs(e['reward']) for e in rows)
        row['raw_share'] = row['absolute_raw_return']/math.fsum(abs(e['raw_return']) for e in rows)
    low, high = pre['severe']
    other_low, other_high = pre['other']
    tails = {}
    for q in map(str, THRESHOLDS):
        data = [r['tails'][q] for r in rows]
        counts = [sum(e['requests'][j] for e in data) for j in (0, 1)]
        costs = interval_sum(e['area_s'] for e in data)
        tails[q] = dict(requests=counts, request_share=[x/n for x in counts],
                        area_s=costs, cost_share=[x/total for x in costs])
    return dict(count=len(rows), requests=n, area_s=total, delay_s=total/n,
                tails=tails, drain_area_s=drain, drain_share=[x/total for x in drain],
                open_area_s=[total-drain[1], total-drain[0]], groups=cohorts,
                severe_open_share=[ratio(low, low+other_high), ratio(high, high+other_low)],
                display_abs=math.fsum(abs(e['reward']) for e in rows),
                raw_abs=math.fsum(abs(e['raw_return']) for e in rows),
                npz_read=sum(r['sha256'] is not None for r in rows),
                final_frames_used=sum(r['final_frame_peak'] is not None for r in rows))


def pair_record(a, b, p, geom):
    n = a['requests']
    require(a['index'] == b['index'] == geom['index'] and n == b['requests']
            and a['hash'] == b['hash'] and (a['arm'], b['arm']) == (0, 1), 'paired flows')
    area = a['total']+b['total']
    delta = a['total']-b['total']
    severe = int(a['backlog'] > 10000)+int(b['backlog'] > 10000)
    norm = p['norm']
    require(len(p['source_area_gap']) == len(p['severe']) == 12
            and abs(math.fsum(p['source_area_gap'])-delta) <= 1.e-8*area
            and any(p['severe']) == bool(severe) == geom['severe']
            and area == geom['total'] and geom['requests'] == 2*n
            and norm == geom['norm'] and norm > 0., 'pair geometry')
    return dict(update=a['update'], system=a['index'], pair=geom['source_pair'], severe=severe,
                requests=2*n, area_s=area, abs_area_gap_s=abs(delta),
                abs_delay_gap_s=abs(a['delay']-b['delay']),
                abs_display_gap=abs(a['reward']-b['reward']), norm=norm,
                norm2=norm*norm, delta2_projection=geom['delta2_projection'])


def pair_summary(pairs):
    columns = ('requests', 'area_s', 'abs_area_gap_s', 'abs_delay_gap_s',
               'abs_display_gap', 'norm', 'norm2', 'delta2_projection')
    def totals(part):
        return {k: math.fsum(p[k] for p in part) for k in columns}
    overall = totals(pairs)
    strata = {}
    for count in (0, 1, 2):
        selected = [p for p in pairs if p['severe'] == count]
        values = totals(selected)
        strata[str(count)] = dict(count=len(selected), totals=values,
                                  shares={k: ratio(v, overall[k]) for k, v in values.items()})
    return dict(count=len(pairs), totals=overall, by_severe_arms=strata)


def strength_reversals(pairs):
    """Compare the two pairs' *absolute* contrasts, not the signs within a pair."""
    require(len(pairs) % 2 == 0, 'partial update')
    flips = []
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        require(a['update'] == b['update'] and (a['pair'], b['pair']) == (0, 1), 'pair order')
        if (a['abs_delay_gap_s']-b['abs_delay_gap_s'])*(a['abs_display_gap']-b['abs_display_gap']) < 0:
            flips.append(a['update'])
    return dict(updates=len(pairs)//2, flips=len(flips), indices=flips)


def audit(name, out, full):
    proof = checked(name)
    manifest_bytes = (proof/'manifest.json').read_bytes()
    meta = json.loads(manifest_bytes)
    src = checked(meta['source'])
    n = meta['command']['through']
    lines = {'updates.jsonl': n, 'episodes.jsonl': 4*n}
    require(n > 0 and meta['command']['run'] == src.name and meta['source_prefix_lines'] == lines
            and set(meta['sha256']) == PRESSURE_FILES, f'manifest {name}')
    files = {}
    for file, expected in meta['sha256'].items():
        data = (proof/file).read_bytes()
        require(digest(data) == expected, f'proof {name}/{file}')
        if file == 'run.json':
            require((src/file).read_bytes() == data, f'metadata {src}')
        if file in lines:
            with (src/file).open('rb') as f:
                require(data.endswith(b'\n') and data == b''.join(f.readline() for _ in range(lines[file])),
                        f'changed prefix {src}/{file}')
        files[file] = data
    summary = json.loads(files['summary.json'])
    require(summary['run'] == src.name and summary['through'] == n and
            summary['source_revision'] == meta['source_revision'] == json.loads(files['run.json'])['revision'],
            'pressure metadata')
    checkpoints = json.loads(files['checkpoints.json'])
    require([c['update'] for c in checkpoints] == list(range(n+1)), 'checkpoint order')
    updates = files['updates.jsonl'].splitlines()
    geometry = files['geometry.jsonl'].splitlines()
    raw = files['episodes.jsonl'].splitlines()
    require(len(updates) == len(geometry) == n and len(raw) == 4*n, 'incomplete proof')
    episodes, pairs = [], []
    for u in range(1, n+1):
        step, g = json.loads(updates[u-1]), json.loads(geometry[u-1])
        require(step['update'] == g['update'] == u and len(step['pair']) == len(g['pairs']) == 2,
                f'update {u}')
        projection = math.fsum(row['delta2_projection'] for row in g['pairs'])
        require(math.isclose(projection, g['delta']**2, rel_tol=1.e-8, abs_tol=1.e-12)
                and math.isclose(step['delta'], g['delta'], rel_tol=1.e-8, abs_tol=1.e-12)
                and g['delta'] == checkpoints[u]['delta'], f'projection {u}')
        rows = [json.loads(x) for x in raw[4*(u-1):4*u]]
        for j, e in enumerate(rows):
            expected = f"192-v1/fit/192941/{('estate', u, j//2)}".encode()
            idx = int.from_bytes(sha256(expected).digest()[:8], 'little')
            require(e['index'] == idx and e['arm'] == j % 2 and e['update'] == u and
                    e['split'] == 'fit' and e['seed'] == 192941, f'launch order {u}/{j}')
            episodes.append(scan_episode(src, e, full))
        for j, p in enumerate(step['pair']):
            require(g['pairs'][j]['source_pair'] == j, f'pair order {u}')
            pairs.append(pair_record(*rows[2*j:2*j+2], p, g['pairs'][j]))

    def panel(width):
        e, p = episodes[-4*width:], pairs[-2*width:]
        return dict(first=e[0]['update'], through=n, episodes=episode_summary(e),
                    pairs=pair_summary(p), strength_reversals=strength_reversals(p))
    all_rows = panel(n)
    severe = all_rows['episodes']['groups']['severe']
    for key in ('area_share', 'display_share'):
        require(math.isclose(severe[key], summary['all']['severe_episode_'+key], rel_tol=1.e-9),
                f'pressure {key}')
    outputs = {f'{name}_{kind}.jsonl': save(out/f'{name}_{kind}.jsonl', rows, True)
               for kind, rows in [('episodes', episodes), ('pairs', pairs)]}
    return dict(source=src.name, source_revision=meta['source_revision'], through=n,
                manifest_sha256=digest(manifest_bytes), inputs_sha256=meta['sha256'], outputs=outputs,
                all=all_rows, last128=panel(128), last512=panel(512))


def ranking(rows):
    """Matched systems, raw costs and two ways to average the bounded display."""
    matched, result = None, {}
    for u in sorted({e['update'] for e in rows}):
        group = [e for e in rows if e['update'] == u]
        keys = {e['system']: (e['requests'], e['hash']) for e in group}
        require(len(keys) == len(group) and (matched is None or keys == matched), 'unmatched system')
        matched = keys
        n = sum(e['requests'] for e in group)
        area = math.fsum(e['area_s'] for e in group)
        d = area/n
        result[u] = dict(systems=len(group), severe=sum(e['peak_boundary'] > 10000 for e in group),
                         requests=n, area_s=area, delay_s=d, display_after_pooling=-d/(1+d),
                         mean_display=math.fsum(e['reward'] for e in group)/len(group),
                         weighted_display=math.fsum(e['reward']*e['requests'] for e in group)/n)
    require(len(result) >= 2, 'need checkpoints')
    comparisons = []
    for i, j in combinations(result, 2):
        delta = {k: result[j][k]-result[i][k] for k in
                 ('delay_s', 'mean_display', 'weighted_display', 'display_after_pooling')}
        flips = {k: delta[k]*delta['delay_s'] > 0 for k in delta if k != 'delay_s'}
        require(not flips['display_after_pooling'], 'monotonicity')
        comparisons.append(dict(before=i, after=j, delta=delta, reversed=flips))
    return dict(checkpoints=result, comparisons=comparisons)


def retained(name, out):
    panel = checked(name)
    data = (panel/'inputs.json').read_bytes()
    hashes = json.loads(data)
    table = (panel/'requests.csv').read_bytes()
    require(digest(table) == hashes['requests.csv'], 'request table changed')
    csv_rows = list(csv.DictReader(io.StringIO(table.decode('utf-8-sig'))))
    indexed = {(int(r['system']), int(r['update'])): r for r in csv_rows}
    require(len(csv_rows) == len(indexed) == 48*3, 'retention rows')
    rows = []
    for i in range(19290000, 19290048):
        anchors = {}
        flow = None
        for source, steps in [('retain_0896', (512, 896)), ('terminal_1536', (896, 1536))]:
            file = f'{source}/{i}.json'
            raw = (BASE/file).read_bytes()
            require(digest(raw) == hashes[file], f'changed {file}')
            group = json.loads(raw)
            require([(e['actor'], e['sensors']) for e in group] == [(a, s) for a in steps for s in steps],
                    f'cross layout {file}')
            for e in group:
                check_record(e)
                key = e['requests'], e['hash'], e['seed']
                require(e['index'] == i and e['split'] == 'audit' and e['arm'] == 0 and
                        (flow is None or flow == key), f'flow {file}')
                flow = key
                u = e['actor']
                if e['sensors'] != u:
                    continue
                ref = indexed[i, u]
                require(int(ref['requests']) == e['requests'] and int(ref['peak']) == e['backlog']
                        and np.allclose([float(ref[k]) for k in
                            ('mean_s', 'cpu_s', 'wire_s', 'access_s', 'startup_s')],
                            [e['delay'], *e['cpu_wire_radio'], e['startup']], rtol=2.e-8, atol=1.e-8),
                        f'cost {file}/{u}')
                row = dict(system=i, update=u, requests=e['requests'], hash=e['hash'], seed=e['seed'],
                           area_s=e['total'], delay_s=e['delay'], peak_boundary=e['backlog'],
                           reward=e['reward'], raw_return=e['raw_return'])
                require(u not in anchors or anchors[u] == row, f'overlap {file}/{u}')
                anchors[u] = row
        rows.extend(anchors.values())
    return dict(panel=name, inputs_sha256=digest(data), csv_sha256=hashes['requests.csv'],
                outputs={'retention.jsonl': save(out/'retention.jsonl', rows, True)}, **ranking(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pressure', nargs='+', required=True)
    parser.add_argument('--retention')
    parser.add_argument('--all-frames', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    require(len(set(args.pressure)) == len(args.pressure), 'duplicate pressure proof')
    out = checked(args.out)
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    hashes = {str(f.relative_to(ROOT)): digest(f.read_bytes())
              for f in [Path(__file__).resolve(), Path(__file__).resolve().with_name('TAIL_COST.md'),
                        ROOT/'tests/test_tail_cost192.py']}
    panels = {}
    for name in args.pressure:
        panels[name] = audit(name, out, args.all_frames)
        print(name, 'through', panels[name]['through'], flush=True)
    retention = retained(args.retention, out) if args.retention else None
    summary = dict(command=vars(args), revision=revision, code_sha256=hashes, panels=panels,
                   retention=retention, seconds=time.perf_counter()-started)
    print(out, 'summary sha256', save(out/'summary.json', summary))


if __name__ == '__main__':
    main()
