"""Offline decomposition of H3-512 forked CPU responses. No simulation or training.

python -B -m research.REBUILD192.response_audit --out response_a

Arm 0 is the selected historical incident, excluded from all resampling statistics.
All odds comparisons hold visited prefixes fixed and remove CPU coordinates from
ALL logits. They are not intervention effects on request outcomes. Physical
branch costs include inherited work until natural drain, divided by new requests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch
from scipy.stats import spearmanr

from simulation.catalog192 import BUS, M, draw, provision


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD192'
FORK, DEV, DRIFT = BASE/'fork512_a', BASE/'h3_dev_36_512', BASE/'drift_a'
WEIGHT = BASE/'h3_duration/w00512.pt'
LABEL = 'h3_duration-512-base'
SOURCES = {}


def record(p):
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    SOURCES[p.relative_to(ROOT).as_posix()] = digest
    return digest


def read(p):
    record(p)
    return json.loads(p.read_bytes())


def arrays(p):
    record(p)
    with np.load(p, allow_pickle=False) as src:
        return dict(src)


def write(p, value):
    with p.open('x', encoding='utf8') as fd:
        json.dump(value, fd, allow_nan=False, indent=2, default=lambda x: x.tolist())


def response():
    meta = read(FORK/'run.json')
    for name in ('training/agent192.py', 'training/learn192.py', 'training/fork192.py',
                 'simulation/catalog192.py', 'simulation/edge192/flow.hpp',
                 'simulation/edge192/decision.cpp', 'simulation/edge192/feasible.hpp'):
        assert record(ROOT/name) == meta['hashes'][Path(name).name]
    digest = record(WEIGHT)
    assert digest == read(FORK/'summary.json')['weight'] == read(DEV/'sources.json')[LABEL]
    assert digest == read(DRIFT/'sources.json')['512']
    assert '--metered' in read(WEIGHT.parent/'run.json')['argv']
    state = torch.load(WEIGHT, weights_only=True, map_location='cpu')
    assert state['update'] == 512
    fitted = state['response']
    gram, coef, table = [fitted[k][0].numpy() for k in ('gram', 'coef', 'table')]
    knots = np.arange(32)/32.
    grid = np.arange(513)
    np.testing.assert_allclose(np.maximum(0., grid[:, None]/512.-knots)@coef, table,
                               rtol=1.e-12, atol=1.e-12)

    def f(x):
        x = np.maximum(x, 0.)
        return np.interp(512.*x/(1.+x), grid, table)

    # Gkk = sum_observations max(0, x/(1+x) - k/32)^2 (before ridge).
    # Every summand is bounded above by the sum. This bounds the historical
    # training inputs, not the forecast ratios on partial deployments.
    limit = knots + np.sqrt(gram.diagonal())
    k = int(limit.argmin())
    upper = limit[k]/(1.-limit[k])
    peak = int(table.argmax())
    x = np.array([.5, 1., 1.5, 2., 3., 5.4, 7., 12., 30.])
    info = dict(sha=digest, revision=meta['revision'], hinge=k, gram=gram[k, k],
                max_training_load_upper_bound=upper, peak_load=peak/(512.-peak),
                peak_response=table[peak], decreasing_after_peak=bool((np.diff(table[peak:]) < 0).all()),
                x=x, response=f(x), symmetric_two_minus_one=2*f(x/2)-f(x))
    return f, upper, info


def prefix(s, a, work, j, k, f, known):
    """Bound the legal row when exact pins are absent from the archives."""
    x = np.zeros_like(a['x'])
    x.flat[a['ids'][:k]] = 1
    own = x[j].astype(bool)
    copies = int(own.sum())
    assert copies in (0, 1)
    # Ignoring pins and completion checks gives a superset. Every actually
    # selected cell must also have been possible at the empty prefix. If the
    # union already exhausts its saved legal count we know that initial mask.
    ok = ~own
    for z in (s.ram, s.disk):
        ok &= (z[:M]@x + z[j] <= z[M:])
    if known.sum() == a['prefix_sites'][0]:
        ok &= known
    count = int(a['prefix_sites'][k])
    assert 0 <= count <= ok.sum()
    if not count:
        return None
    rho = ((x/np.maximum(1, x.sum(1, keepdims=True)))*work).sum(0)
    half_old = rho - own*work[j]*.5
    old_delta = (f(half_old)-f(rho)).sum()
    new_host = rho + work[j]/(1+copies)
    delta = old_delta + f(new_host) - f(rho)
    # At any valid NEW host own is false. Other hosts see at most the
    # change on the previous copy. A smaller peak is not queue stability.
    peak = np.maximum(half_old.max(), new_host)
    missing = int(ok.sum()-count)

    def bounds(test):
        n = int((ok & test).sum())
        return [max(0, n-missing), min(n, count)]

    d = np.sort(delta[ok])
    result = dict(k=k, sites=count, extra_candidates=missing, old_delta=old_delta,
                  delta_minmax_outer=[d[0], d[-1]], mean_bounds=[d[:count].mean(), d[-count:].mean()],
                  positive=bounds(delta > 0), reduced_peak=bounds(peak < rho.max()),
                  both=bounds((delta > 0) & (peak < rho.max())), prior_peak=rho.max())
    for key in ('p_row', 'p_no_cpu', 'p_no_wire', 'p_no_counts', 'p_no_static', 'p_stop'):
        result[key] = a[key][k]
    if a['ids'][k]//s.n == j:
        h = int(a['ids'][k] % s.n)
        assert ok[h]
        result.update(pick=h, selected_delta=delta[h], stage_load=work[j, h]/(copies+1),
                      host_load=new_host[h], conditional_probability=np.exp(a['logp'][k])/a['p_row'][k])
    return result


def arm(s, a, r, j, work, predicted, observed, mean_capacity, f, known):
    x, ids, frames = a['x'], a['ids'], a['frames']
    np.testing.assert_array_equal(np.sort(ids[:-1]), np.flatnonzero(x))
    assert ids[-1] == x.size and frames[-1, 23] == 0
    assert frames[:, 4].max() == r['backlog']
    assert a['history'].sum() == r['requests']
    area = a['exposure'].sum()
    np.testing.assert_allclose([area, frames[:, 3].sum(), area/r['requests']],
                               [r['area'], r['area'], r['delay']], rtol=2.e-8)
    occ = a['exposure'][:s.n]/7200.
    np.testing.assert_allclose(occ.sum()*7200., r['cpu_area'])
    p = np.flatnonzero(ids//s.n == j)
    assert len(p) == r['count'] and p[0] == r['first']
    one = prefix(s, a, work, j, int(p[0]), f, known)
    two = prefix(s, a, work, j, int(p[0]+1), f, known)
    actual_two = prefix(s, a, work, j, int(p[1]), f, known) if len(p) > 1 else None
    assert actual_two is None or two is not None
    alloc = x/x.sum(1, keepdims=True)
    load = a['load'][:s.n]
    err = np.abs((alloc*work).sum(0)-load).max()
    assert err < 1.e-11
    # Offline sensitivity only. Replace demand/supply separately with the
    # full-step averages. These do not reconstruct stochastic dispatch,
    # inherited work or delayed admissions, nor are they actor inputs.
    actual_rate = (alloc*work*(observed/predicted)[BUS, None]).sum(0)
    avg_cap = (alloc*s.work*predicted[BUS, None]).sum(0)/mean_capacity
    both = (alloc*s.work*observed[BUS, None]).sum(0)/mean_capacity
    return dict(arm=r['arm'], replicas=len(p), backlog=r['backlog'], delay=r['delay'],
                first=one, next=two, actual_second=actual_two, cpu_area=r['cpu_area'],
                logsum_observed=np.log1p(occ).sum(), logsum_fitted=f(load).sum(),
                fitted_observed_rate=f(actual_rate).sum(), fitted_mean_supply=f(avg_cap).sum(),
                fitted_both=f(both).sum(), modeled_peak=load.max(), load_err=err)


def describe(rows, upper):
    first = [r['first'] for r in rows]
    nxt = [r['next'] for r in rows if r['next'] is not None]
    second = [r['actual_second'] for r in rows if r['actual_second'] is not None]

    def effect(items):
        return dict(n=len(items), lower=sum(a['p_row'] < a['p_no_cpu'] for a in items),
                    higher=sum(a['p_row'] > a['p_no_cpu'] for a in items),
                    all_positive=sum(a['positive'][0] == a['sites'] for a in items))

    groups = {}
    for name, low, high in [('one', 1, 1), ('two', 2, 2), ('three_plus', 3, 9999)]:
        group = [r for r in rows if low <= r['replicas'] <= high]
        groups[name] = dict(n=len(group), severe=sum(r['backlog'] > 10000 for r in group),
                            median_delay=np.median([r['delay'] for r in group]) if group else None)
    return dict(n=len(rows), severe=sum(r['backlog'] > 10000 for r in rows), groups=groups,
                first=effect(first), next=effect(nxt), actual_second=effect(second),
                first_beyond_support=sum(a['host_load'] > upper for a in first),
                max_load_err=max(r['load_err'] for r in rows))


def audit(case, f, upper):
    i, t, j, h = case
    s = provision(draw('dev', i))
    data = read(FORK/f'{i}.json')
    assert data['case'] == list(case)
    rows = data['rows']
    assert len(rows) == 65 and len({r['hash'] for r in rows}) == 1
    branches = [arrays(FORK/f'{i}_{k}.npz') for k in range(len(rows))]
    ref = arrays(DRIFT/f'{i}_{t}_ref.npz')
    old = arrays(DEV/f'{i}_{LABEL}_0.npz')
    a = branches[0]
    for key in set(ref) & set(a):
        np.testing.assert_array_equal(ref[key], a[key])
    np.testing.assert_array_equal(ref['paths'], a['ids'])
    np.testing.assert_array_equal(ref['forecast'][0], a['rates'])
    for key in ('rates', 'x', 'load'):
        np.testing.assert_array_equal(a[key], old[key][t])
    np.testing.assert_array_equal(old['history'][8*t:8*t+8], a['history'])
    np.testing.assert_array_equal(old['frames'][8*t:8*t+8, 4], a['frames'][:, 4])
    assert a['x'][j].sum() == 1 and a['x'][j, h]
    # Solve for the initial CPU capacities from final archived work ratios.
    # All 65 branches share the same external inputs. Verify every host
    # occurs and every reconstructed final load agrees across branches.
    predicted = a['rates'].sum(0)
    observed = a['history'].sum((0, 1))/7200.
    assert np.all(predicted > 0)
    raw = predicted[BUS, None]*s.work
    cap = np.zeros(s.n)
    for b in branches:
        np.testing.assert_array_equal(a['rates'], b['rates'])
        np.testing.assert_array_equal(a['history'], b['history'])
        x = b['x']
        used = x.any(0)
        total = ((x/x.sum(1, keepdims=True))*raw).sum(0)
        cap[used] = total[used]/b['load'][:s.n][used]
    assert np.all((cap >= .60*s.rates[:s.n]) & (cap <= .98*s.rates[:s.n]))
    mean_cap = old['offered'][t, 2, :s.n]/7200.
    known = np.any([b['x'][j] for b in branches], axis=0)
    assert known.sum() <= a['prefix_sites'][0]
    out = [arm(s, b, r, j, raw/cap, predicted, observed, mean_cap, f, known)
           for b, r in zip(branches, rows)]
    assert [r['arm'] for r in out] == list(range(65))
    samples = out[1:]
    summary = describe(samples, upper)
    y = np.array([r['cpu_area'] for r in samples])
    stats = {}
    for metric in ('logsum_observed', 'logsum_fitted', 'fitted_observed_rate',
                   'fitted_mean_supply', 'fitted_both', 'modeled_peak', 'delay'):
        z = np.array([r[metric] for r in samples])
        m, n = np.triu_indices(len(z), 1)
        stats[metric] = dict(spearman=spearmanr(y, z).statistic,
                             reversed_pairs=np.sum((y[m]-y[n])*(z[m]-z[n]) < 0),
                             pairs=len(m), min_arm=1+z.argmin(), max_arm=1+z.argmax())
    summary.update(case=case, supplied_rate=predicted[BUS[j]], observed_rate=observed[BUS[j]],
                   historical=out[0], vs_cpu_area=stats)
    return summary, out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if not args.out.startswith('response_') or Path(args.out).name != args.out:
        raise ValueError('use a new response_* directory')
    dst = BASE/args.out
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    record(Path(__file__).resolve())
    f, upper, info = response()
    systems, arms = {}, {}
    for case in ((37, 135, 6, 9), (39, 271, 12, 20), (40, 225, 18, 15), (42, 195, 12, 31)):
        i = case[0]
        systems[i], arms[i] = audit(case, f, upper)
        print(i, systems[i]['severe'], systems[i]['first_beyond_support'],
              systems[i]['vs_cpu_area']['logsum_fitted'])
    pooled = describe([r for values in arms.values() for r in values[1:]], upper)
    summary = dict(response=info, systems=systems, pooled=pooled,
                   note='Selected dev states. Arm 0 excluded. Counts describe conditional samples, '
                        'not population risk. Next means the very next prefix with a legal site, '
                        'if available immediately after first placement. All indices zero-based.')
    dst.mkdir()
    write(dst/'arms.json', arms)
    write(dst/'sources.json', SOURCES)
    write(dst/'summary.json', summary)
    print(dst, pooled)


if __name__ == '__main__':
    main()
