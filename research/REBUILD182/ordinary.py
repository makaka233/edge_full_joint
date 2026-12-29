"""Post-hoc accounting of recorded REBUILD182 branches. No policy or simulator calls.

    python -B research/REBUILD182/ordinary.py --limit 160

The fixed-origin comparison is a static service calculation, not an alternate
scheduling run. It holds the real stage origins fixed as well as the placements.
"""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[2]/'runs'/'results'/'REBUILD182'
SOURCES = ('G1', 'L1', 'G2', 'L2')
BRANCHES, STEPS, PERIOD = 4, 3, 7200
TOLERANCE_S = 1e-9


def by_branch(v):
    return v.reshape(BRANCHES, -1).sum(1)


def dispatch(data, pending, boundary):
    """Reprice observed dispatches with the current catalog, before queues."""
    x = data['action_x'].astype(float)
    od = data['y_od']
    if not (np.all(x.sum(2) > 0) and not np.any(od*(1.-x[:, :, None, :]))):
        raise ValueError('Uncovered stage or dispatch outside deployed set')
    st, factor = data['s_stages'], data['s_factor']
    cpu = st[:, :, 3:4]*factor/data['s_nodes'][:, None, :, 0]
    links = data['s_links']
    if not np.all(links == links[0]):
        raise ValueError('Link configuration changed within a scored batch')
    routes = (data['s_routes']/links[0, :, 2]).sum(-1)
    bare = cpu[:, :, None, :] + st[:, :, 4, None, None]*routes[None, None, :, :]
    minimum = np.where(x[:, :, None, :], bare, np.inf).min(-1)
    uniform = x/x.sum(2, keepdims=True)
    origins = od.sum(-1)
    fast = (factor == .25)
    # Older requests retain their own catalog. No request-frame IDs are in y_od.
    # An old request at a boundary can start at most one complete chain afterwards.
    longest = int(np.bincount(st[0, :, 0].astype(int)).max())
    visits = by_branch(od)
    older = np.minimum(visits, longest*(pending+boundary[:, :-1].sum(1)))
    return dict(visits=visits, old_visit_bound=older,
                min_hits=by_branch(od*(bare <= minimum[:, :, :, None]+TOLERANCE_S)),
                fast_visits=by_branch(od*fast[:, :, None, :]),
                local_visits=by_branch(od*np.eye(32)[None, None, :, :]),
                fast_copies=by_branch(x*fast), copies=by_branch(x),
                observed_s=by_branch(bare*od),
                uniform_s=by_branch(bare*uniform[:, :, None, :]*origins[:, :, :, None]),
                minimum_s=by_branch(minimum*origins))


def collect(source, limit):
    folder = BASE/source
    meta = json.loads((folder/'run.json').read_text('utf8'))
    records = []
    with (folder/'updates.jsonl').open(encoding='utf8') as log:
        for k in range(1, limit+1):
            row = json.loads(next(log))
            start = row['check']['start_metrics']
            if (row['step'] != k or row['length'] != BRANCHES*STEPS or row['periods'] != STEPS
                    or row['trace'] != f'episode_{k:04d}.npz'):
                raise ValueError((source, k))
            with np.load(folder/row['trace'], allow_pickle=False) as a:
                # Confirm matched branch starts, time indices and external requests.
                for key in ('s_previous', 's_carry', 's_residual', 's_nodes', 's_stages',
                            's_history', 's_factor', 's_t'):
                    first = a[key][::STEPS]
                    if not np.all(first == first[0]):
                        raise ValueError((source, k, key))
                if not np.all(a['fingerprint'][:, 0].reshape(BRANCHES, STEPS) == a['fingerprint'][:STEPS, 0]):
                    raise ValueError((source, k, 'external requests'))
                n = a['y_arrived'][STEPS-1::STEPS] - start['completed']
                cost = a['y_delay'][STEPS-1::STEPS] - start['delay']
                if (not np.all(n == n[0]) or n.sum() != row['arrivals']
                        or not np.isclose(cost.sum(), row['total_delay_s'], rtol=3e-8, atol=.001)):
                    raise ValueError((source, k, 'settlement'))
                boundary = a['y_boundary_pending'].reshape(BRANCHES, STEPS)
                busy = a['y_served'].reshape(BRANCHES, STEPS, 22, 136).sum(2)
                load = busy.max(1)/PERIOD
                served = busy.sum(1)
                dwell = a['y_boundary_dwell'].reshape(BRANCHES, STEPS, 3024).sum(1)
                cpu = served[:, :32].sum(1)
                wire = served[:, 32:].sum(1)
                tail = by_branch(a['y_tail'])
                if not np.allclose(cost, dwell.sum(1)+tail+start['age'], rtol=3e-8, atol=.001):
                    raise ValueError((source, k, 'residence accounting'))
                fields = dict(requests=n, cost_s=cost, start=np.full(BRANCHES, start['pending']),
                              peak=boundary.max(1), cpu_util=load[:, :32].max(1),
                              wire_util=load[:, 32:].max(1), cpu_service_s=cpu, wire_service_s=wire,
                              cpu_contention_s=dwell[:, :704].sum(1)-cpu,
                              wire_contention_s=dwell[:, 704:2992].sum(1)-wire,
                              access_s=dwell[:, 2992:].sum(1), settlement_s=tail,
                              inherited_s=np.full(BRANCHES, start['age']),
                              **dispatch(a, start['pending'], boundary))
                records.append(fields)
    return ({key: np.concatenate([v[key] for v in records]) for key in records[0]},
            {k: meta[k] for k in ('version', 'dll_sha256', 'initial_seed')})


def quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist()


def summary(a, keep):
    selected = int(keep.sum())
    if not selected:
        return dict(branches=0, four_branch_batches=0)
    t = {key: v[keep].sum() for key, v in a.items()}
    ms = 1000./t['requests']
    visits = t['visits']
    delay = 1000*a['cost_s']/a['requests']
    all_four = keep.reshape(-1, BRANCHES).all(1)
    result = dict(branches=selected, requests=int(t['requests']), four_branch_batches=int(all_four.sum()),
                  branch_mean_ms_p10_p50_p90=quantiles(delay[keep]), mean_ms=t['cost_s']*ms,
                  components_ms={key: t[key+'_s']*ms for key in (
                      'access', 'cpu_service', 'wire_service', 'cpu_contention',
                      'wire_contention', 'settlement', 'inherited')},
                  mean_replicas=t['copies']/(selected*STEPS), fast_replica_fraction=t['fast_copies']/t['copies'],
                  dispatches=int(visits), fast_dispatch_fraction=t['fast_visits']/visits,
                  local_dispatch_fraction=t['local_visits']/visits,
                  minimum_hit_fraction=t['min_hits']/visits,
                  older_frame_dispatch_fraction_upper_bound=t['old_visit_bound']/visits,
                  fixed_origin_service_ms={key: t[key+'_s']*ms for key in ('observed', 'uniform', 'minimum')})
    if all_four.any():
        def spread(y):
            return quantiles(np.ptp(y.reshape(-1, BRANCHES)[all_four], axis=1))
        result.update(whole_batch_range_ms_p10_p50_p90=spread(delay),
                      whole_batch_mean_replica_range_p10_p50_p90=spread(a['copies']/STEPS))
    return result


def groups(a):
    peak = np.maximum(a['start'], a['peak'])
    quiet = peak <= 100
    cpu, wire = a['cpu_util'], a['wire_util']
    u = np.maximum(cpu, wire)
    masks = dict(all=np.ones_like(quiet), quiet=quiet, low=quiet & (u < .90),
                 mid=quiet & (u >= .90) & (u < .99), busy=quiet & (u >= .99),
                 cpu_only=quiet & (cpu >= .90) & (wire < .90),
                 wire_only=quiet & (cpu < .90) & (wire >= .90),
                 both=quiet & (cpu >= .90) & (wire >= .90),
                 boundary101_10k=(peak > 100) & (peak <= 10000), severe=peak > 10000)
    return {key: summary(a, keep) for key, keep in masks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=160)
    limit = parser.parse_args().limit
    if limit <= 0:
        parser.error('limit must be positive')
    output = dict(limit=limit, sources={}, diagnostics={}, tie_tolerance_s=TOLERANCE_S,
                  notes=[
                      'Post-hoc training subsets. All four three-period branches per update retained in all.',
                      'Quiet means starting backlog and each ordinary boundary <=100. Utilization is maximum served/7200 across resources and periods. Low <90%, mid [90%,99%), busy >=99% within quiet.',
                      'Whole-batch ranges require all four branches in that subset. Quantiles weight batches equally. Component means weight requests.',
                      'Contention is ordinary residence minus allocated service. Settlement and previously accrued age are shown separately.',
                      'Static fixed-origin service uses actual dispatch counts, current frame and fixed deployed sets. It excludes queueing, access and downstream rerouting. No counterfactual simulation or causal gain is implied.',
                      'Old requests can use earlier frame work and input. Their dispatch fraction is bounded using starting and intervening queues times maximum chain length. This caveat only affects the static pricing diagnostic.',
                      'Fast means work factor 0.25. Local means same origin and destination. Minimum hits include ties.'
                  ])
    banks = []
    for source in SOURCES:
        bank, info = collect(source, limit)
        output['sources'][source] = info
        output['diagnostics'][source] = groups(bank)
        banks.append(bank)
    output['diagnostics']['all'] = groups({k: np.concatenate([a[k] for a in banks]) for k in banks[0]})
    out = BASE/f'ordinary_{limit:04d}.json'
    out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf8')
    print(out)
    print(output['diagnostics']['all']['low'])


if __name__ == '__main__':
    main()
