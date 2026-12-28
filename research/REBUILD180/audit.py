"""Recompute REBUILD180 outcomes from recorded deployments without fitting a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

if __package__:
    from .evaluate import SOURCES, SEEDS, STEPS, MAIN, HARD, BASE
else:
    from evaluate import SOURCES, SEEDS, STEPS, MAIN, HARD, BASE


def read(path):
    return json.loads(path.read_text('utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(x, tag):
    if not x:
        raise ValueError(str(tag))


def recorded(row, path):
    with np.load(path, allow_pickle=False) as a:
        x, st, nd = a['action_x'], a['s_stages'], a['s_nodes']
        require(x.shape == (12, 22, 32) and np.all(x <= 1) and np.all(x.sum(2) > 0), path)
        require(np.all(x.transpose(0, 2, 1) @ st[:, :, 6:8] <= nd[:, :, 1:3]), path)
        seq = a['action_actions']
        lengths = a['length']
        require(np.array_equal(lengths, x.sum((1, 2))+1), path)
        require(len(seq) == lengths.sum() and np.isfinite(a['action_logp']).all(), path)
        p = 0
        for action, n in zip(x, lengths):
            require(seq[p+n-1] == 704 and np.array_equal(
                np.sort(seq[p:p+n-1]), np.flatnonzero(action)), path)
            p += n
        done = a['y_done'].reshape(4, 3)
        require(np.all(done[:, -1]) and not done[:, :-1].any(), path)
        require(not a['y_pending'][2::3].any() and np.array_equal(
            a['y_completed'][2::3], a['y_arrived'][2::3]), path)
        require(np.all(a['fingerprint'][:, 0].reshape(4, 3) == a['fingerprint'][:3, 0]), path)
        d = a['y_dwell']
        require(np.allclose(d.sum(1), a['y_cost'], rtol=3e-8, atol=1e-4), path)
        start = row['check']['start_metrics']
        total = float(a['y_delay'][2::3].sum()-4*start['delay'])
        require(math.isclose(total, row['total_delay_s'], rel_tol=3e-8, abs_tol=.001), path)
        require(math.isclose(float(d.sum()+4*start['age']), total, rel_tol=3e-8, abs_tol=.001), path)
        require(row['arrivals'] == int(a['y_arrived'][2::3].sum())-4*start['completed'], path)
        require(row['pending_10k'] == int((a['y_boundary_pending'] > 10000).sum()), path)
        return float(a['action_entropy'].sum()) / len(seq)


def window(rows):
    delay = math.fsum(r['total_delay_s'] for r in rows)
    n = sum(r['arrivals'] for r in rows)
    age = math.fsum(r['inherited_age_s'] for r in rows)
    return dict(first=rows[0]['step'], last=rows[-1]['step'], ms=1000*delay/n,
                inherited_ms=1000*age/n, batch_median_ms=statistics.median(r['mean_s']*1000 for r in rows),
                peak=max(r['pending_peak'] for r in rows), severe=sum(r['pending_10k'] for r in rows),
                forced=sum(r['forced'] for r in rows), k=statistics.mean(r['mean_k'] for r in rows),
                entropy=statistics.mean(r['entropy'] for r in rows),
                seconds=math.fsum(r['seconds'] for r in rows))


def training(name, limit):
    path = BASE/name
    cfg = read(path/'run.json')
    rows = [json.loads(line) for line in (path/'updates.jsonl').read_text('utf8').splitlines()[:limit]]
    require(len(rows) == limit and cfg['init'] == 'random', name)
    require(cfg['config']['updates'] >= limit, path)
    if limit == cfg['config']['updates']:
        require(read(path/'complete.json')['deployments'] == limit*12, path)
    require((path/'step_0000.pt').is_file(), name)
    for i, r in enumerate(rows, 1):
        require(r['step'] == i and r['deployments'] == i*12 and r['length'] == 12
                and r['periods'] == 3 and r['completed'] == r['arrivals']
                and r['replay'] <= 1e-7 and r['check']['extra'] == int(i%4 != 0)
                and r['mean_s'] == -r['reward'] and math.isclose(
                    r['total_delay_s']/r['arrivals'], r['mean_s'])
                and (path/r['checkpoint']).is_file(), name)
        r['entropy'] = recorded(r, path/r['trace'])
    return dict(run=name, init=cfg['init'], version=cfg['version'], clock=cfg['started'],
                seconds=rows[-1]['elapsed'], max_replay=max(r['replay'] for r in rows),
                max_absolute_area_error=max(r['check']['conservation_max'] for r in rows),
                count=limit*12, extra=sum(r['check']['extra'] for r in rows),
                weights=sha(path/rows[-1]['checkpoint']), total=window(rows),
                blocks=[window(rows[i:i+32]) for i in range(0, limit, 32)])


def panel(run, name, k, seeds, h, inputs):
    directory = BASE/run
    s = read(directory/'summary.json')
    source = BASE/name if name != '178003' else BASE.parent/'REBUILD178'/'F_178003_b'
    require(s['source'] == name and s['steps'] == [k] and s['complete']
            and s['periods'] == h and s['ablate'] == 'none' and s['seeds'] == list(seeds)
            and s['temp'] == (.2 if run.startswith('const_') else None)
            and sha(source/f'step_{k:04d}.pt') == s['weights'][str(k)], run)
    flows = s['flows']
    require([r['seed'] for r in flows] == list(seeds), run)
    for r in flows:
        tag = (r['seed'], h)
        require(inputs.setdefault(tag, r['input_digest']) == r['input_digest'], run)
        require(r['complete'] and r['arrived'] == r['completed'] and r['pending'] == 0
                and sha(directory/r['log']) == r['log_sha256'], run)
    n = sum(r['arrived'] for r in flows)
    ms = {k: 1000*math.fsum(r[k+'_s'] for r in flows)/n for k in ('request','cpu','wire','access')}
    require(math.isclose(ms['request'], ms['cpu']+ms['wire']+ms['access'], rel_tol=2e-8), run)
    return dict(ms=ms, severe=sum(r['pending_10k'] for r in flows),
                peak=max(r['peak_pending'] for r in flows), n=n,
                individual_ms=[r['mean_s']*1000 for r in flows],
                replicas=statistics.mean(r['mean_replicas'] for r in flows),
                inference_ms=1000*sum(r['inference_s'] for r in flows)/(h*len(seeds)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=512, choices=STEPS[1:])
    args = p.parse_args()
    inputs, results = {}, {}
    for name in SOURCES:
        train = training(name, args.limit)
        results[name] = train
        print(name, 'training', [(w['last'],round(w['ms'],2),w['severe']) for w in train['blocks']])
        for prefix in ('dev','const'):
            key = {k: panel(f'{prefix}_{name}_{k:04d}', name, k, SEEDS, 6, inputs)
                   for k in STEPS if k <= args.limit}
            train[prefix] = key
            print(prefix, [round(v['ms']['request'],3) for v in key.values()])
    if args.limit == 512:
        for prefix, seeds in [('main', MAIN), ('hard', HARD)]:
            for name in (*SOURCES, '178003'):
                outcome = panel(prefix+'_'+name, name, 96 if name=='178003' else 512, seeds, 168, inputs)
                results.setdefault(name, {})[prefix] = outcome
                print(name, prefix, round(outcome['ms']['request'], 3), outcome['severe'])
    results['paired_external_inputs'] = {str(k): v for k, v in inputs.items()}
    out = BASE/f'audit_{args.limit:04d}.json'
    out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
