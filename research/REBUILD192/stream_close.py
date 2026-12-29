"""Single-use physical audit of CLOCKSCORE. No training or model inputs."""
import argparse
from contextlib import contextmanager
import ctypes as C
from dataclasses import fields
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from research.REBUILD192 import s_clock as sc
from simulation.catalog192 import BUS, B, M, key
from training.clockscore192 import ClockArm, score_pair
from training.run192 import write
from training.speed192 import equal, sha


ROOT = sc.ROOT
HEADER = sc.PROBE.with_name('close_verify.hpp')
NATIVE = ('source', 'policy', 'arm', 'arrived', 'finished', 'events', 'free',
          'drain_events', 'drain_free', 'terminal', 'closed')
require = sc.require


def independent(folder):
    # Private instance of the same compiler and native bindings as s_clock.
    spec = importlib.util.spec_from_file_location('_stream_close_builder', sc.proof.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = module.generate

    def generate():
        src = base().decode()
        # The three clock observers plus an independent per-admission witness.
        for pos, suffix in (
            ('    SProof probe;', '\n    std::vector<double> clock_done,clock_live,clock_arrivals;'),
            ('    void occupancy(double t){', '\n        clock_live.insert(clock_live.end(),{t,double(active)});'),
            ('            --refs[h];',
             '\n            clock_done.insert(clock_done.end(),{double(j.key),double(j.i),double(z),now});'),
            ('        jobs[k]=Job{key,now,now,scale,a,b,first[b],entry[a],-1};',
             '\n        clock_arrivals.insert(clock_arrivals.end(),{double(key),now,double(a),double(b),scale});'),
        ):
            require(src.count(pos) == 1, 'unreviewed hook '+pos)
            src = src.replace(pos, pos+suffix)
        return b'\n'.join((src.encode(), sc.PROBE.read_bytes(), HEADER.read_bytes()))

    module.generate = generate
    engine = module.independent(folder)
    lib = engine.load()
    p = C.c_void_p
    for func, types in [(lib.e192_clock, [p, C.c_int, p, p, p, p]),
                        (lib.e192_clock_tape, [p, p, C.c_uint64, p, C.c_uint64]),
                        (lib.e192_close_verify, [p, p, p, C.c_uint64])]:
        func.argtypes, func.restype = types, C.c_int
    return engine


def measured(engine, data, side):
    """Read the actual closed report before deleting this world, also test early refusal."""
    evidence = {}

    @contextmanager
    def observe(*args, **kwargs):
        with engine.World(*args, **kwargs) as w:
            ptr = engine.ptr
            report = np.full(len(sc.proof.ref.METRICS)+128, np.nan)
            verify = w.lib.e192_close_verify
            require(verify(w.h, None, None, 0) == -1 and
                    w.lib.e192_probe_report(w.h, ptr(report), report.size) != 0,
                    'premature report accepted')
            yield w
            count = int(w.history.sum())
            require(0 < count < 1000000, 'unexpected fixture volume')
            admissions = np.empty((count, 5))
            witness = np.empty(len(NATIVE), np.uint64)
            require(verify(w.h, ptr(witness), ptr(admissions), count) == 0, 'native close')
            require(w.lib.e192_probe_report(w.h, ptr(report), report.size) == 0
                    and np.isfinite(report).all(), 'missing native report')
            evidence.update(admissions=admissions, witness=witness, report=report)

    # Scope the observer to this one call. No global or on-disk module mutation.
    wrapper = SimpleNamespace(**{**vars(engine), 'World': observe})
    a, row, visits, emitted, ties = sc.execute(wrapper, data, side)
    stats = decode(evidence['report'], emitted)
    return a, row, visits, stats, ties, evidence


def decode(report, emitted):
    """Use only e192_probe_report bytes for score_pair. Repeated reads must agree."""
    names = sc.proof.ref.METRICS
    require(report.shape == (len(names)+128,) and np.isfinite(report).all(), 'native report')
    stats = dict(zip(names, report[:len(names)], strict=True))
    stats.update(score=report[-128:-64].copy(), gradient=report[-64:].copy())
    for k, v in stats.items():
        alias = {'noise_span': 'legacy_span', 'outside_noise_span': 'outside_legacy_span'}.get(k, k)
        require(alias in emitted and np.array_equal(emitted[alias], v), 'report changed '+k)
    return stats


def fingerprint(items):
    h = sha256()
    for k, value in sorted(items.items()):
        arr = np.asarray(value)
        require(not arr.dtype.hasobject, 'unstable identity')
        meta = json.dumps([k, arr.dtype.str, arr.shape, arr.nbytes]).encode()
        h.update(len(meta).to_bytes(8, 'little'))
        h.update(meta)
        h.update(arr.tobytes())
    return h.hexdigest()


def identities(data):
    s, (cdf, caps), weights = data
    layers, speed = sc.config(s, 100.)
    inputs = {f.name: getattr(s, f.name) for f in fields(s)}
    inputs.update(cdf=cdf, caps=caps, layers=layers, speed=speed,
                  arrival=np.uint64(key(s.split, s.index, 'arrival')))
    return fingerprint(inputs), fingerprint(dict(weights, domain=sc.DOMAIN))


def check_native(witness, source, policy, side, n, stats):
    require(witness.shape == (len(NATIVE),) and witness.dtype == np.uint64, 'address witness')
    native = dict(zip(NATIVE, map(int, witness), strict=True))
    expected = dict(source=source, policy=policy, arm=side, arrived=n, finished=n, terminal=1, closed=1)
    expected.update({k: stats[k] for k in ('events', 'free', 'drain_events', 'drain_free')})
    require(native == expected and side in (0, 1) and source != policy, 'native key or inventory')
    return native


def addresses(trace, arm, n):
    """Unique counter prefixes. Block indices are free, tie words have another tag."""
    free = trace[:, 4] > 1
    triples = trace[free][:, [0, 1, 6]]
    require(arm in (0, 1) and np.isfinite(triples).all() and
            (triples == np.floor(triples)).all() and (triples >= 0).all() and
            (triples < [n, M, 65536]).all(), 'S counter bounds')
    req, stage, node = triples.astype(np.uint64).T
    tag = (arm << 23) | (stage << 16) | node
    # A shared key is valid only when the actual counter spaces are disjoint.
    result = np.column_stack((req, (0x53 << 24) | tag, (0x54 << 24) | tag))
    require(len(np.unique(result[:, :2], axis=0)) == len(result), 'repeated S address')
    return result


def disjoint(left, right):
    """An injective tag check also covers unused blocks and tie domains."""
    for side, rows in enumerate((left, right)):
        for j, tag in ((1, 0x53), (2, 0x54)):
            require(np.all(rows[:, j] >> 23 == 2*tag+side), 'S counter overlap')
        require(np.array_equal(rows[:, 1] & 0xffffff, rows[:, 2] & 0xffffff),
                'tie counter alignment')


def check_admissions(admissions, a, native, actions):
    req, t, ap, biz, scale = admissions.T
    require(len(req) == native['arrived'] and np.isfinite(admissions).all(), 'admission count')
    np.testing.assert_array_equal(req, np.arange(len(req)))
    np.testing.assert_array_equal(scale, .5+sc.proof.ref.uniform(req.astype(np.uint64)+877, native['source']))
    live = a['live']
    np.testing.assert_array_equal(t, live[np.diff(live[:, 1], append=0) == 1, 0])
    require(np.all((t >= 0) & (t < sc.SECONDS*sc.PERIODS)) and
            (ap == np.floor(ap)).all() and (biz == np.floor(biz)).all() and
            ((0 <= ap) & (ap < a['history'].shape[1])).all() and
            ((0 <= biz) & (biz < B)).all(), 'admission range')
    history = np.zeros_like(a['history'])
    np.add.at(history, ((t//900).astype(int), ap.astype(int), biz.astype(int)), 1)
    np.testing.assert_array_equal(history, a['history'])
    np.testing.assert_array_equal(actions >= 0, biz[:, None] == BUS)


def event_reference(end, other_end, epoch, at, scores):
    """Independent per-event integration at fixed realized policy, including drain."""
    end, other_end, epoch, at, scores = map(np.asarray, (end, other_end, epoch, at, scores))
    k = len(end)
    require(k and end.shape == other_end.shape == (k,) and epoch.dtype.kind in 'iu'
            and epoch.shape == at.shape == (len(scores),) and scores.ndim == 2
            and np.isfinite(scores).all() and np.isfinite(at).all()
            and np.all((0 <= epoch) & (epoch < k)), 'event layout')
    begin = np.r_[0., end[:-1]]
    other = np.diff(other_end, prepend=0.)
    require((end >= begin).all() and (other >= 0).all()
            and (at >= begin[epoch]-1.e-8).all() and (at <= end[epoch]+1.e-8).all(), 'event area')
    raw = np.zeros((k, scores.shape[1]))
    paired = np.zeros_like(raw)
    # For each event contribute to its own opportunity from its actual area
    # clock, then to every later opportunity in full. No opposite event index.
    for j in range(k):
        earlier = epoch < j
        here = epoch == j
        v = earlier*(end[j]-begin[j]) + here*(end[j]-at)
        raw[j] = v @ scores
        paired[j] = (v-(earlier | here)*other[j]) @ scores
    own = end[-1]-at
    baseline = other_end[-1]-np.r_[0., other_end[:-1]][epoch]
    require(sc.relative(raw.sum(0), own@scores) < 1.e-8 and
            sc.relative(paired.sum(0), (own-baseline)@scores) < 1.e-8, 'event suffix')
    return raw, paired


def one(engine, data, side, dest):
    s, tape, weights = data
    ids = identities(data)
    a, row, visits, stats, ties, evidence = measured(engine, data, side)
    require(ids == identities(data), 'world input changed')
    native = check_native(evidence['witness'], key(s.split, s.index, 'arrival'),
                          key(s.split, s.index, ('S', sc.DOMAIN)), side, row['requests'], stats)
    ledger = sc.physical(data, a, row)
    td = sc.replay_td(engine, data, side, a, visits)
    ss = sc.replay_s(data, native['arm'], a, row, stats)
    check_admissions(evidence['admissions'], a, native, ss[4])
    counters = addresses(a['trace'], native['arm'], row['requests'])
    require(len(counters) == stats['scored_candidates'], 'candidate count')
    clocks, details = sc.check_clocks(a, td, ss)
    if s.index == sc.STRESS:
        holds = np.asarray(ss[5])
        require(holds[:, 2].sum() and holds[:, 3].sum() and clocks['S_free_drain'] > 0,
                'missing pin reuse, retirement or settlement')
    # Recompute all decision opportunities and replay physically with the
    # same actual S choices. These actions cannot be used for another policy.
    b, row2, marks, _, _ = sc.execute(engine, data, side, playback=ss[4])
    equal(a, b, 'same-path dispatch')
    require(row == row2 and ids == identities(data), 'path replay')
    for v, q in zip(visits, marks, strict=True):
        for field in ('kind', 'step', 'seed', 'ids', 'lp', 'masks', 'scores'):
            np.testing.assert_array_equal(v[field], q[field])

    # Pass the closed report directly, no construction from a['state'].
    # The scorer cannot consult our independent event reconstruction.
    arm = ClockArm({k: a[k] for k in ('trigger', 'x', 'state', 'counts', 'history', 'frame')},
                   visits, row, stats, *ids, native['policy'], native['arm'])
    end = sc.area_at(a['live'], a['frame'][sc.STEP-1::sc.STEP, 19])
    path = dest/f'{s.index}_{side}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **a, **td[4], **details, **evidence, counters=counters,
                            end=end, cdf=tape[0], caps=tape[1], actions=ss[4],
                            weights_T=weights['T'], weights_D=weights['D'], weights_S=weights['S'])
    result = dict(system=s.index, arm=side, native=native, row=row, physical=ledger, clock=clocks,
                  trigger=a['trigger'], ties=ties, holds=ss[5], logp=stats['sum_logp'],
                  external_id=ids[0], policy_id=ids[1], candidate_addresses=len(counters),
                  streams=[{k: v[k] for k in ('kind', 'step', 'seed')} for v in visits],
                  early_report_rejected=True, repeated_native_report_equal=True,
                  physical_replay_bitwise=True, file=path.name, sha256=sha(path))
    write(path.with_suffix('.json'), result)
    return SimpleNamespace(arm=arm, result=result, end=end, events=details, counters=counters,
                           arrivals=evidence['admissions'], actions=ss[4])


def reference(left, right, field):
    def contribution(own, other):
        details = own.events
        return event_reference(own.end, other.end, details['events'][:, 1].astype(int),
                               details['reconstructed_area'], details[field])
    a, b = contribution(left, right), contribution(right, left)
    return tuple(.5*(x+y) for x, y in zip(a, b, strict=True))


def compare(left, right, proof):
    """Raw, paired and baseline-only effects by cost interval and parameter block."""
    ref = reference(left, right, 'event_score')
    fd = reference(left, right, 'event_derivative')
    require(proof.requests == len(left.arrivals) and np.isclose(
            proof.area, .5*(left.end[-1]+right.end[-1]), rtol=1.e-9, atol=1.e-7), 'pair totals')
    errors, arrays = {}, {}
    for name, actual, expected, approx in zip(
            ('raw', 'paired', 'baseline'),
            (proof.raw_intervals, proof.paired_intervals, proof.raw_intervals-proof.paired_intervals),
            (*ref, ref[0]-ref[1]), (*fd, fd[0]-fd[1]), strict=True):
        errors[name] = {}
        for kind, sl in sc.SLICES.items():
            p, q, r = actual[:, sl], expected[:, sl], approx[:, sl]
            intervals = max(sc.relative(x, y) for x, y in zip(p, q, strict=True))
            total = sc.relative(p.sum(0), q.sum(0))
            finite = sc.relative(p.sum(0), r.sum(0))
            require(max(total, intervals) < 1.e-8 and finite < 1.e-6, 'clock mismatch '+name+kind)
            errors[name][kind] = dict(total=total, worst_interval=intervals,
                                      finite_difference=finite, norm=np.linalg.norm(p.sum(0)))
        arrays[name] = actual
        arrays[name+'_event'] = expected
        arrays[name+'_fd'] = approx
    return errors, arrays


def paired(engine, index, dest):
    data = sc.case(index)
    left, right = [one(engine, data, side, dest) for side in (0, 1)]
    equal({'admissions': left.arrivals}, {'admissions': right.arrivals}, 'actual admissions')
    disjoint(left.counters, right.counters)
    arms = [left.result, right.result]
    require(arms[0]['native']['policy'] == arms[1]['native']['policy'] and
            arms[0]['native']['source'] == arms[1]['native']['source'], 'unexpected world key')
    seeds = [v['seed'] for a in arms for v in a['streams']]
    seeds.extend(arms[0]['native'][k] for k in ('source', 'policy'))
    seeds.extend(key('audit', index, (sc.DOMAIN, 'weight', k)) for k in sc.WIDTH)
    require(len(set(seeds)) == len(seeds), 'seed reuse')
    changes = int(np.count_nonzero(left.actions != right.actions))
    require(changes and arms[0]['clock']['calls'] != arms[1]['clock']['calls'], 'fixture coverage')
    proof = score_pair(left.arm, right.arm)
    errors, arrays = compare(left, right, proof)
    path = dest/f'{index}_pair.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays, total_raw=proof.raw, total_paired=proof.paired)
    return dict(system=index, arms=arms, errors=errors, mean_area=proof.area, requests=proof.requests,
                delay_s=proof.area/proof.requests, changed_destinations=changes,
                same_admissions_bitwise=True, counter_domains_disjoint=True,
                file=path.name, sha256=sha(path))


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--run', required=True)
    name = parser.parse_args(argv).run
    require(name.isidentifier() and name.startswith('stream_close_'), 'output name')
    dest = sc.OUT/name
    dest.mkdir(exist_ok=False)
    files = [HEADER, sc.PROBE, Path(__file__).resolve(), Path(sc.__file__), Path(sc.proof.__file__),
             Path(sc.proof.ref.__file__), ROOT/'tests/test_stream_close192.py',
             ROOT/'research/REBUILD192/STREAM_CLOSE.md', ROOT/'research/REBUILD192/s_entropy.py',
             ROOT/'training/clockscore192.py', ROOT/'training/management192.py',
             ROOT/'training/noise192.py', ROOT/'training/speed192.py', ROOT/'training/run192.py',
             ROOT/'simulation/catalog192.py', ROOT/'simulation/world192.py']
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    with sc.single_core() as cpu:
        started = time.perf_counter()
        engine = independent(dest)
        binary = Path(engine.load()._name)
        build = sc.proof.read(binary.parent/'build.json')
        write(dest/'run.json', dict(
            revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            command=['python', '-B', '-m', 'research.REBUILD192.stream_close', '--run', name],
            affinity=cpu, sources=sources, library=binary.parent.name, build=build,
            periods=sc.PERIODS, seconds=sc.SECONDS, domain=sc.DOMAIN, native=NATIVE,
            report=[*sc.proof.ref.METRICS, 'prefix[64]', 'integral[64]'],
            admissions='request time_s AP business scale',
            counters='request gumbel_tag tie_tag, implicit block number, native policy key',
            events='kind(0=T 1=D 2=S) step time_s area logp action forced request stage',
            trace='request stage time_s area count chosen node source logit logp scale work rate qcpu local qfirst',
            scores='T[3] D[5] S[64]', trigger='-1 initial D, 0 hold, 1 invoke',
            baseline='opposite suffix starting at current opportunity, including full settlement'))
        cases = []
        for index in (sc.AUDIT, sc.STRESS):
            result = paired(engine, index, dest)
            cases.append(result)
            print(index, result['requests'], result['errors'], flush=True)
        require(all(sha(ROOT/p) == h for p, h in sources.items()) and sha(binary) == build['sha256']
                and sc.proof.ref.physical() == build['inputs']['physical']
                and sha(binary.parent/'engine.cpp') == build['inputs']['generated'], 'changed inputs')
        summary = dict(cases=cases, hashes={p.name: sha(p) for p in dest.iterdir() if p.is_file()},
                       elapsed_s=time.perf_counter()-started, process=sc.proof.ref.memory(),
                       scope='Synthetic clock probes, no training, no formal overhead or independence claim.')
        write(dest/'summary.json', summary)
    return summary


if __name__ == '__main__':
    main()
