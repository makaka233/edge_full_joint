"""Validate existing REBUILD182 evidence and generate signed Reward plots. No simulation."""
import argparse
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.REBUILD180 import audit as ledger
from research.REBUILD182.evaluate import DEV, MAIN, PANELS
from research.REBUILD182.plot import curves, render

BASE = ROOT/'runs'/'results'/'REBUILD182'
SOURCES = ('G1', 'L1', 'G2', 'L2')
VARIANTS = {'G': 'graph', 'L': 'shared', 'A': 'aware'}
STEPS = PANELS['dev'][0]
read, sha, expect = ledger.read, ledger.sha, ledger.require


def close(a, b):
    return math.isclose(a, b, rel_tol=3e-8, abs_tol=1e-4)


def draw_seed(seed, index, purpose):
    return int(np.random.SeedSequence((182, seed, index, purpose)).generate_state(1)[0])


def batch(row, path, stream_factors, signature, carry=None):
    """Additional 182 checks beyond 180's matrix, sequence, costs and settlement audit."""
    k = row['step']
    stream, offset = divmod(k-1, 4)
    block, start = row['block'], row['check']['start_metrics']
    expect(row['mode'] == 7 and row['stream'] == stream and block['start'] == 3*offset
           and start['t'] == block['start'] and block['h'] == 3 and block['limit'] == 12
           and (block['carrier'] in range(4) if offset < 3 else block['carrier'] is None)
           and row['scored'] == 12 and 0 <= row['replay'] <= 1e-7, path)
    expect(start['arrived']-start['completed'] == start['pending'] >= 0
           and row['new_arrivals'] == row['check']['arrivals']
           and row['inherited'] == 4*start['pending']
           and row['arrivals'] == row['new_arrivals']+row['inherited'] > 0
           and close(row['inherited_age_s'], 4*start['age'])
           and close(row['total_delay_s'], row['request_s']+row['inherited_age_s']), path)
    with np.load(path, allow_pickle=False) as a:
        factor = a['s_factor']
        expect(factor.shape == (12, 22, 32) and np.isfinite(factor).all()
               and np.all(factor == factor[0]), f'factor drift within {path}')
        digest = hashlib.sha256(factor[0].tobytes()).hexdigest()
        expect(digest == stream_factors.setdefault(stream, digest), f'factor drift at {path}')
        expect(np.array_equal(a['s_t'], 3*offset + np.tile(np.arange(3), 4)), path)
        if offset:
            expect(carry is not None and carry[0] == start['pending']
                   and np.all(a['s_previous'][::3] == carry[1]), f'continuation at {path}')
        else:
            expect(carry is None and start['pending'] == 0 and start['arrived'] == 0, path)
        arrived = a['y_arrived']
        expect(np.all(arrived.reshape(4, 3) == arrived[:3])
               and np.array_equal(arrived-a['y_completed'], a['y_pending']), path)
        signature.update(f'{row["seed"]} {block["carrier"]} {digest}\n'.encode())
        signature.update(a['fingerprint'][:3, 0].tobytes())
        signature.update(arrived[:3].tobytes())
        for key in ('s_history', 's_valid', 's_nodes', 's_stages', 's_links', 's_alpha', 's_beta'):
            values = a[key].reshape(4, 3, -1)
            expect(np.all(values == values[0]), f'divergent external {key} at {path}')
            signature.update(values[0].tobytes())
        for key in ('s_routes', 'seed', 'category', 'sign'):
            signature.update(a[key].tobytes())

        x, seq, lp = a['action_x'], a['action_actions'], a['action_logp']
        expect(np.all((x == 0) | (x == 1)) and lp.shape == seq.shape
               and np.all(lp <= 1e-7) and np.isfinite(a['action_logz']).all()
               and np.isfinite(a['action_entropy']).all()
               and np.isfinite(a['action_z']).all()
               and int(a['action_forced'].sum()) == row['forced']
               and np.allclose(x.sum(2).mean(0), row['copies'])
               and close(x.sum()/12, row['mean_k']), path)
        dwell = a['y_dwell']
        expect(dwell.shape == (12, 3024) and np.isfinite(dwell).all()
               and close(dwell[:, :704].sum(), row['cpu_s'])
               and close(dwell[:, 704:2992].sum(), row['wire_s'])
               and close(dwell[:, 2992:].sum(), row['access_s'])
               and close(dwell.sum(), row['request_s'])
               and close(a['y_tail'].sum(), row['tail_s'])
               and int(a['y_boundary_pending'].max()) == row['pending_peak'], path)
        branch = (a['y_delay'][2::3]-start['delay'])/(row['arrivals']/4)
        expect(np.allclose(branch, row['individual'], rtol=3e-8, atol=1e-7), path)
        if offset < 3:
            j = 3*block['carrier'] + 2
            return int(a['y_boundary_pending'][j]), x[j].copy()


def training(source, limit, scenes, signatures):
    folder = BASE/source
    meta = read(folder/'run.json')
    seed = 182000 + int(source[1])
    cfg = meta['config']
    expect(cfg['command'] == 'train182' and cfg['run'] == source and cfg['seed'] == seed and cfg['mode'] == 7
           and cfg['variant'] == VARIANTS[source[0]] and 0 < limit <= cfg['updates'] <= 1280
           and meta['initial_seed'] == draw_seed(seed, 0, 2)
           and meta['scenes'] == [draw_seed(seed, i, 0) for i in range((cfg['updates']+3)//4)]
           and meta['scenes'] == scenes.setdefault(seed, meta['scenes']), source)
    # Only parse the requested complete prefix, even if the trainer is appending.
    with (folder/'updates.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(line) for line in islice(f, limit)]
    expect(len(rows) == limit, f'{source}: requested {limit} batches, found {len(rows)}')
    for k, row in enumerate(rows, 1):
        expect(row['trace'] == f'episode_{k:04d}.npz'
               and row['checkpoint'] == f'step_{k:04d}.pt'
               and row['block']['carrier'] == (draw_seed(seed, k, 1) % 4 if k % 4 else None)
               and math.isclose(row['temperature'], .18+.82*math.exp(-(k-1)/55.))
               and all(math.isfinite(z) for z in (*row['raw_norm'], *row['learning_rates'],
                                                  row['displacement'], row['adv_rms']))
               and row['seed'] == meta['scenes'][(k-1)//4], (source, k))
    previous = ledger.BASE
    try:
        ledger.BASE = BASE
        result = ledger.training(source, limit)
    finally:
        ledger.BASE = previous
    factors, signature, carry = {}, hashlib.sha256(), None
    for row in rows:
        carry = batch(row, folder/row['trace'], factors, signature, carry)
    fingerprint = signature.hexdigest()
    expect(fingerprint == signatures.setdefault(seed, fingerprint),
           f'{source}: different paired external input, sampling seed or carrier')
    result.update(seed=seed, variant=cfg['variant'], updates=limit, curves=curves(rows),
                  input_sha256=fingerprint, factor_sha256=list(factors.values()),
                  requests=sum(r['arrivals'] for r in rows),
                  severe_fraction=result['total']['severe']/result['count'],
                  replay_source='maximum recorded during on-policy training replay')
    return result


def flow(folder, f, periods, registry):
    """Rebuild the ordered exogenous signature and per-flow ledger from the raw rows."""
    seed = f['seed']
    expect(f['mode'] == 7 and f['periods'] == periods and f['path'] == f'm7_s{seed}.jsonl', folder)
    path = folder/f['path']
    expect(sha(path) == f['sha256'], path)
    rows = [json.loads(line) for line in path.read_text('utf8').splitlines()]
    expect(len(rows) == periods and rows[-1]['completed'] == rows[-1]['arrived']
           == f['n'] == f['count'] == f['completed'] > 0 and rows[-1]['remaining'] == 0, path)
    h, area = hashlib.sha256(), 0.
    for j, v in enumerate(rows):
        where = (path, j)
        draw = draw_seed(seed, j, 3)
        expect(v['index'] == j and v['seed'] == seed and v['mode'] == 7 and not v['reused']
               and v['done'] == (j == periods-1) and v['draw'] == draw
               and v['factor'] == f['factor'] and v['network'] == f['network']
               and 0 <= v['replay'] <= 1e-7 and math.isfinite(v['logz'])
               and math.isfinite(v['conditional_logp']), where)
        h.update((' '.join(str(v[k]) for k in ('seed', 'mode', 'index', 'draw', 'fingerprint',
                                              'arrived', 'frame', 'network', 'factor'))+'\n').encode())
        x = np.unpackbits(np.frombuffer(bytes.fromhex(v['x_hex']), dtype=np.uint8)).reshape(22, 32)
        expect(np.all(x.sum(1) > 0) and x.sum(1).tolist() == v['copies']
               and x.sum(0).tolist() == v['node_copies'], where)
        area += v['request_s']
        expect(v['arrived']-v['completed'] == v['remaining'] >= 0
               and (v['done'] or v['pending'] == v['remaining'])
               and close(v['request_s'], math.fsum(v['parts']))
               and close(area, v['cumulative_delay_s']+v['outstanding_age_s'])
               and close(v['parts'][0], math.fsum(v['stage_cpu_s']))
               and close(v['parts'][0], math.fsum(v['node_cpu_s']))
               and close(v['parts'][1], math.fsum(v['stage_wire_s'])), where)
        for key in ('busy', 'dwell'):
            link = v['links'][key]
            shares = link['stage_s']
            expect(0 <= link['link'] < 104 and len(shares) == 22
                   and close(math.fsum(shares), link['seconds'])
                   and link['stage'] == (int(np.argmax(shares)) if link['seconds'] else None), where)
    expect(h.hexdigest() == f['inputs'] == registry.setdefault(seed, f['inputs']), path)
    expect(close(area, f['request_s']) and close(f['mean_s'], area/f['n'])
           and close(f['tail_s'], math.fsum(r['tail_s'] for r in rows))
           and np.allclose(np.sum([v['parts'] for v in rows], axis=0), f['parts'], rtol=3e-8)
           and f['severe'] == sum(v['pending'] > 10000 for v in rows)
           and f['peak'] == max(v['pending'] for v in rows)
           and f['replay'] == max(v['replay'] for v in rows)
           and f['forced'] == sum(v['forced'] for v in rows)
           and f['decisions'] == periods == f['forced']+f['active']
           and close(f['mean_k'], sum(sum(v['copies']) for v in rows)/periods), path)


def panel(source, tag, step, registry):
    name = f'{tag}_{source}_{step:04d}'
    folder = BASE/name
    _, seeds, periods, temp, ablate = PANELS[tag]
    s = read(folder/'summary.json')
    cfg, flows = s['config'], s['flows']
    expect(s['complete'] and s['variant'] == VARIANTS[source[0]]
           and cfg['command'] == 'evaluate182' and cfg['run'] == name
           and cfg['source'] == source and cfg['step'] == step and not cfg['fixed']
           and cfg['seeds'] == list(seeds) and cfg['periods'] == periods and cfg['modes'] == [7]
           and cfg['ablate'] == ablate and cfg['temp'] == temp
           and math.isclose(s['temperature'], (.18+.82*math.exp(-step/55.) if temp is None else temp),
                            abs_tol=1e-7)
           and s['weight'] == sha(BASE/source/f'step_{step:04d}.pt')
           and [r['seed'] for r in flows] == list(seeds), name)
    entries = [json.loads(line) for line in (folder/'flows.jsonl').read_text('utf8').splitlines()]
    expect(sorted(entries, key=lambda v: v['seed']) == flows, name)
    for f in flows:
        flow(folder, f, periods, registry)
    a = s['aggregate']['7']
    n = sum(v['n'] for v in flows)
    total = math.fsum(v['request_s'] for v in flows)
    expect(a['n'] == a['count'] == n and close(total, a['request_s'])
           and math.isclose(total/n, a['mean_s'], rel_tol=2e-8)
           and np.allclose(a['parts_ms'], np.sum([f['parts'] for f in flows], axis=0)*1000/n)
           and a['peak'] == max(f['peak'] for f in flows)
           and a['replay'] == max(f['replay'] for f in flows)
           and all(a[key] == sum(v[key] for v in flows)
                   for key in ('forced', 'active', 'decisions', 'severe')), name)
    # Quantile bins are only present in the original evaluator. Do not average flow quantiles.
    return dict(**a, name=name, weight=s['weight'], temperature=s['temperature'],
                percentile_source='pooled evaluator histogram, not recomputed from individual bins',
                reward_s=-total/n, individual_ms=[1000*v['mean_s'] for v in flows],
                individual_severe=[v['severe'] for v in flows], inputs=[v['inputs'] for v in flows],
                inference_ms=1000*a['inference_s']/a['decisions'])


def evaluations(results, limit):
    registry = {}
    for source, r in results.items():
        r['dev'] = {k: panel(source, 'dev', k, registry) for k in STEPS if k <= limit}
        if limit == STEPS[-1]:
            r['main'] = panel(source, 'main', limit, registry)
        # Optional paired diagnostics are never a prerequisite for an official audit.
        r['optional'], r['missing_optional'] = {}, []
        for tag in ('mid', 'base', 'history'):
            if tag != 'mid' and not source.startswith('G'):
                continue
            for k in PANELS[tag][0]:
                if k > limit:
                    continue
                name = f'{tag}_{source}_{k:04d}'
                if (BASE/name/'summary.json').is_file():
                    r['optional'][name] = panel(source, tag, k, registry)
                else:
                    r['missing_optional'].append(name)
        print(source, 'development ms', [(k, round(v['mean_s']*1000, 3), v['severe'])
                                         for k, v in r['dev'].items()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, choices=STEPS[1:], default=1280)
    p.add_argument('--sources', nargs='+', choices=SOURCES+('A1',), default=SOURCES)
    p.add_argument('--training-only', action='store_true')
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        p.error('Duplicate sources')
    scenes, signatures, results = {}, {}, {}
    for source in args.sources:
        r = results[source] = training(source, args.limit, scenes, signatures)
        print(source, r['updates'], 'updates, weighted training ms', r['total']['ms'],
              'severe boundaries', r['total']['severe'], '/', r['count'], flush=True)
    seeds = sum(scenes.values(), []) + list(DEV) + list(MAIN)
    expect(len(set(seeds)) == len(seeds), 'Overlap across training / development / testing')
    if not args.training_only:
        evaluations(results, args.limit)
    phase = 'train' if args.training_only else 'full'
    suffix = f'{phase}_{args.limit:04d}_' + '_'.join(args.sources)
    out = BASE/f'audit_{suffix}.json'
    payload = json.dumps(results, indent=2, allow_nan=False)
    for seed in scenes:
        group = {s: r for s, r in results.items() if r['seed'] == seed}
        chart = BASE/f'reward_{suffix}_{seed}.png'
        with render(group) as image:
            image.save(chart, dpi=(180, 180))
        print(chart)
    out.write_text(payload, encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
