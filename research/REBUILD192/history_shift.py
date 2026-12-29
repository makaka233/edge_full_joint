"""Offline H3/H5 duration extrapolation audit on identical 28-day histories.

python -B -m research.REBUILD192.history_shift --out history_shift_a

No queue or deployment is replayed. Aggregate prediction quality does not
establish a causal effect on policy decisions. All time indices are zero-based.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch
from scipy.special import xlogy
from simulation.catalog192 import BUS, draw
from training.forecast192 import Forecast


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD192'
SYSTEMS = range(36, 44)
GROUPS = {'H3_512': ('h3', 'h3_duration', 512),
          'H3_1000': ('h3', 'h3_duration', 1000),
          'H5_48': ('h5', 'h5_exposure', 48)}
FRAMES, STEPS, LIMIT, SECONDS = 2688, 336, 88, 7200
SOURCES = {}


def digest(path):
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    SOURCES[path.relative_to(ROOT).as_posix()] = h
    return h


def read(path):
    digest(path)
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf8') as fd:
        json.dump(data, fd, allow_nan=False, indent=1, default=lambda x: x.tolist())


def retrieve(name, reference):
    short, src, u = GROUPS[name]
    study = BASE/f'{short}_dev_36_{u}'
    tag = f'{src}-{u}-base'
    meta = read(study/'run.json')
    args = read(BASE/src/'run.json')['argv']
    assert int(args[args.index('--steps')+1]) == 12
    for fn in ('training/forecast192.py', 'simulation/catalog192.py'):
        assert digest(ROOT/fn) == meta['hashes'][Path(fn).name]
    path = BASE/src/f'w{u:05d}.pt'
    assert digest(path) == read(study/'sources.json')[tag]
    state = torch.load(path, weights_only=True, map_location='cpu')
    assert (state['update'], state['seed']) == (u, 192941)
    if short == 'h5':
        same = BASE/'h3_duration/w00048.pt'
        digest(same)
        early = torch.load(same, weights_only=True, map_location='cpu')['forecast']
        for k, v in early.items():
            assert torch.equal(v, state['forecast'][k])
    net = Forecast().eval()
    net.load_state_dict(state['forecast'])
    rates, onsets, peak, events, areas = [], [], [], [], []
    for i in SYSTEMS:
        row = read(study/f'{i}.json')[tag][0]
        path = study/f'{i}_{tag}_0.npz'
        digest(path)
        with np.load(path, allow_pickle=False) as a:
            history = a['history']
            frames, x, load = a['frames'], a['x'], a['load']
            exposure = a['exposure']
            rates.append(a['rates'])
        assert history.shape == (FRAMES, 32, 8)
        assert frames[-1, 23] == 0 and history.sum() == row['requests']
        np.testing.assert_array_equal(history.sum((1, 2)), frames[:, 0])
        np.testing.assert_allclose(exposure.sum(), row['total'], rtol=2.e-8)
        np.testing.assert_allclose(exposure.sum(1), frames[:, 3].reshape(STEPS, 8).sum(1), rtol=2.e-8)
        if i not in reference:
            reference[i] = (history, row['hash'])
        np.testing.assert_array_equal(reference[i][0], history)
        assert reference[i][1] == row['hash']
        severe = frames[:, 4] > 10000
        start = severe & ~np.r_[False, severe[:-1]]
        onsets.append(start.reshape(STEPS, 8).any(1))
        peak.append(frames[:, 4].reshape(STEPS, 8).max(1))
        areas.append(exposure.sum(1))
        s = draw('dev', i)
        for k in np.flatnonzero(start):
            t = int(k//8)
            h = int(exposure[t].argmax())
            event = dict(system=i, frame=k, step=t, resource=h,
                         peak=peak[-1][t], entry=frames[8*t-1, 4] if t else 0,
                         exposure=areas[-1][t], resource_share=exposure[t, h]/areas[-1][t])
            # Identify a proxy stage by static work share on the CPU with
            # largest *step* exposure. The ledger has no per-step stage shares.
            if h < s.n and x[t, :, h].any():
                rate = rates[-1][t].sum(0)
                work = s.work[:, h]*x[t, :, h]*rate[BUS]/x[t].sum(1)
                j = int(work.argmax())
                event.update(host_load=load[t, h], stage=j, business=int(BUS[j]),
                             copies=x[t, j].sum(), predicted_host_share=work[j]/work.sum())
            events.append(event)
    return net, np.stack(rates), np.stack(onsets), np.stack(peak), np.stack(areas), events


def readout(net, pooled, lengths):
    """Same trained readout. Alter only the explicit log duration input."""
    x = pooled.log1p()
    service = net.service.weight.expand(len(x), 32, -1, -1)
    d = lengths.float().log1p()[:, None, None, None].expand_as(x[..., :1])
    z = net.cell(torch.cat((x, service, d), -1))
    row = z.mean(1, keepdim=True).expand_as(z)
    site = z.mean(2, keepdim=True).expand_as(z)
    return net.readout(torch.cat((z, row, site), -1)).squeeze(-1).exp()/900.


def replay(net, history, archived):
    # Only one decision time at a time. Each batch holds eight systems with
    # equal-length visible prefixes. No future padding or target enters pooling.
    z = {k: np.empty_like(archived) for k in ('last88', 'duration_only', 'pool_only')}
    max_error, max_relative = 0., 0.
    for t in range(STEPS):
        k = t*8
        full = history[:, :k]
        recent = history[:, max(0, k-LIMIT):k]
        lengths = torch.full((len(full),), k)
        short = lengths.clamp_max(LIMIT)
        p = net._pool(full, lengths)
        q = net._pool(recent, short) if k > LIMIT else p
        pred = net(full, lengths)
        torch.testing.assert_close(readout(net, p, lengths), pred, rtol=0, atol=0)
        for i, item in enumerate(full):
            # Reproduce the archived singleton call, including float32 kernels.
            native = net(item[None], lengths[i:i+1])[0].numpy()
            np.testing.assert_array_equal(native, archived[i, t])
        err = abs(pred.numpy()-archived[:, t])
        max_error = max(max_error, err.max())
        max_relative = max(max_relative, (err/archived[:, t]).max())
        np.testing.assert_allclose(pred.numpy(), archived[:, t], rtol=1.e-5, atol=1.e-8)
        if k <= LIMIT:
            for v in z.values():
                v[:, t] = archived[:, t]
        else:
            z['last88'][:, t] = net(recent, short).numpy()
            torch.testing.assert_close(readout(net, q, short), net(recent, short), rtol=0, atol=0)
            z['duration_only'][:, t] = readout(net, p, short).numpy()
            z['pool_only'][:, t] = readout(net, q, lengths).numpy()
    return z, dict(single_exact=len(history)*STEPS, batch_max_absolute=max_error,
                   batch_max_relative=max_relative)


def metrics(pred, obs):
    """Input is (system-step, AP, service), in counts over 7200 seconds."""
    def score(y, mu):
        total = y.sum()
        denom = y.reshape(len(y), -1).sum(1)
        diff = abs(y-mu)
        per_step = diff.reshape(len(y), -1).sum(1)/denom
        missed = y[mu == 0].sum()
        # No pseudocounts. Empirical zero against positive arrivals implies
        # infinite Poisson loss, represented by null and the missed count.
        dev = None if missed else (mu-y+xlogy(y, y)-xlogy(y, mu)).sum()/total
        return dict(wape=diff.sum()/total, signed=(mu.sum()-total)/total,
                    error_p50_p90=np.quantile(per_step, [.5, .9]),
                    missed_at_zero=missed, half_deviance_per_request=dev)
    business, rates = obs.sum(1), pred.sum(1)
    return dict(cell=score(obs, pred), business=score(business, rates),
                abs_error_business=abs(business-rates).sum(0),
                signed_error_business=(rates-business).sum(0))


def stats(predictions, counts, mask):
    y = counts[mask]
    if not len(y):
        return dict(n=0)
    result = dict(n=len(y), requests=y.sum(), by_business=y.sum((0, 1)), methods={})
    for name, arr in predictions.items():
        if name == 'previous8' and mask[:, 0].any():
            continue
        result['methods'][name] = metrics(arr[mask]*SECONDS, y)
    return result


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out', required=True)
    out = parser.parse_args().out
    if not out.startswith('history_shift_') or Path(out).name != out:
        raise ValueError('use a new history_shift_* directory')
    dst = BASE/out
    if dst.exists():
        raise FileExistsError(dst)
    digest(Path(__file__).resolve())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    reference = {}
    models = {name: retrieve(name, reference) for name in GROUPS}
    h = np.stack([reference[i][0] for i in SYSTEMS])
    counts = h.reshape(8, STEPS, 8, 32, 8).sum(2)
    history = torch.from_numpy(h).float()
    # t=0 has no previous-rate observation. Zero here is a storage sentinel
    # excluded from all summaries; the validity mask is saved explicitly.
    previous = np.zeros_like(counts, dtype=float)
    previous[:, 1:] = counts[:, :-1]/SECONDS
    t = np.broadcast_to(np.arange(STEPS), counts.shape[:2])
    long = t >= 12
    selectors = dict(no_history=t == 0, first_11=(t > 0) & ~long, later=long,
                     day_2_to_7=long & (t < 84), day_8_to_28=t >= 84)
    artifacts = dict(observed_counts=counts, previous8=previous, previous8_valid=t > 0)
    for name, (_, _, onset, peak, area, _) in models.items():
        selectors[name+'_onset'] = onset
        selectors[name+'_onset_later'] = onset & long
        selectors[name+'_prior_later'] = np.c_[onset[:, 1:], np.zeros(8, bool)] & long
        artifacts[name+'_peak'] = peak
        artifacts[name+'_area'] = area
        artifacts[name+'_onset'] = onset
    selectors['H3_new_1000_later'] = long & models['H3_1000'][2] & ~models['H3_512'][2]
    systems = {}
    for name, (net, original, onset, peak, area, events) in models.items():
        alternatives, checks = replay(net, history, original)
        predictions = dict(archive=original, **alternatives, previous8=previous)
        for k, v in predictions.items():
            if k != 'previous8':
                artifacts[f'{name}_{k}'] = v.astype('float32')
                np.testing.assert_array_equal(artifacts[f'{name}_{k}'], v)
        parts = {k: stats(predictions, counts, sel) for k, sel in selectors.items()}
        per_system = {i: stats(predictions, counts, long & (np.arange(8)[:, None] == i-36))
                      for i in SYSTEMS}
        systems[name] = dict(replay=checks, slices=parts, per_system_later=per_system,
                             requests=counts.sum(), delay=area.sum()/counts.sum(),
                             onset_frames=len(events), later_onsets=(onset & long).sum())
        print(name, checks, 'later WAPE cells/business',
              {k: [v['cell']['wape'], v['business']['wape']]
               for k, v in parts['later']['methods'].items()}, flush=True)
    # Cross-evaluate the same dominant stage on all checkpoints, including
    # counterexamples where the later network is more accurate at failure.
    events = []
    for name, entry in models.items():
        for r in entry[-1]:
            i, k = r['system']-36, r['step']
            r.update(owner=name, history_frames=k*8)
            if 'business' in r:
                b = r['business']
                rates = {f'{n}_{m}': artifacts[f'{n}_{m}'][i, k, :, b].sum(dtype=float)
                         for n in models for m in ('archive', 'last88', 'duration_only', 'pool_only')}
                r.update(actual_rate=counts[i, k, :, b].sum()/SECONDS, predictions=rates,
                         previous_rate=previous[i, k, :, b].sum() if k else None)
            events.append(r)
    notes = dict(
        methods='archive uses full visible prefix as saved. last88 keeps only the latest up to 88 '
                'frames, including a shortened clock input. duration_only retains the original '
                'pool and caps only the explicit log length. pool_only keeps the original length '
                'input and shortens only the pooling window. previous8 is the observed preceding '
                'two-hour rate, undefined at t=0. The trained model is unchanged.',
        units='WAPE is absolute error divided by requests, computed at AP-by-service and '
              'service levels. Signed bias is predicted minus observed divided by observed. '
              'Deviance is half Poisson deviance per request. Null means infinite with positive '
              'arrivals at zero prediction. Per-service errors are counts. Saved network rates '
              'are requests per second. The previous8 validity mask excludes t=0.',
        events='A frame crosses from <=10000 to >10000 remaining. Onset uses the forecast already '
               'visible at the beginning of that step. Prior means that of the preceding step. '
               'Later means t>=12, beyond the 88-frame maximum in training. Masks transfer '
               'identically to all checkpoints. New means no H3-512 crossing at that step, '
               'not necessarily a normal H3-512 state. Dominant CPU stage designation uses '
               'a modeled work share, not measured per-stage exposure.',
        limits='Errors are on identical exogenous arrivals. The internal physical states differ. '
               'No counterfactual deployment, change in queue or generalization effect is measured. '
               'The presence of an onset is a post-hoc outcome. System steps are correlated.')
    dst.mkdir()
    np.savez_compressed(dst/'predictions.npz', **artifacts)
    save(dst/'sources.json', SOURCES)
    save(dst/'events.json', events)
    save(dst/'summary.json', dict(notes=notes, models=systems, identical_H3_H5_forecast_48=True,
                                  elapsed_s=time.perf_counter()-start))
    print(dst, len(events), 'onset frames')


if __name__ == '__main__':
    with torch.inference_mode():
        main()
