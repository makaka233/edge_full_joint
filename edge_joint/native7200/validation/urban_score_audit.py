"""Inspect sealed historic scores, with optional replay of the original physical inputs."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import RESULTS
from .environment_b_pair import require
from .urban_graph_audit import identity, save

SCORES_SHA = 'df143c3256025388618c07632184af0383c6d3ba68793e8389560cf375b67894'
ROOT = RESULTS / 'URBAN_D_SCORE_20261213'
CASES = list(product((13, 14), (23, 26), (0, 4, 8)))
ARMS = 'ABCD'


def read(path):
    return json.loads(path.read_bytes())


def matrix(row):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(row['matrix_hex']), np.uint8)).reshape(28, 32).astype(bool)
    require(sha256(x).hexdigest() == row['matrix_sha256'], 'Action bytes disagree')
    return x


def summarize(rows):
    report = {}
    for seed in (13, 14):
        group = [row for row in rows if row['seed'] == seed]
        require(len(group) == 6 and len({(x['offset'],x['sigma']) for x in group}) == 1,
                'Expected a frozen per-initialization calibration')
        weights = [.5 if not x['period'] else 1. for x in group]
        metrics = {}
        for a in ARMS:
            metrics[a] = {k:float(np.average([r['metrics'][a][k] for r in group], weights=weights))
                          for k in group[0]['metrics'][a]}
        for a in 'BCD':
            metrics[a]['aligned_without_diversity_loss'] = (
                metrics[a]['mean_hamming'] < metrics['A']['mean_hamming']
                and metrics[a]['marginal_error'] < metrics['A']['marginal_error']
                and metrics[a]['pair_hamming'] >= metrics['A']['pair_hamming'])
        report[str(seed)] = metrics
    return report


def selected(folder):
    summary = read(folder/'summary.json')
    require(summary['status'] == 'verified' and summary['actions'] == 216, 'Incomplete zero-GS audit')
    expected = {'s%d_day%d_p%d.json' % t for t in CASES} | {'identity.json'}
    require(set(summary['hashes']) == expected and
            all(digest(folder/name) == v for name,v in summary['hashes'].items()), 'Evidence mismatch')
    require(digest(folder/'summary.json') == SCORES_SHA, 'Unregistered score archive')
    cases = {23:{}, 26:{}}
    for seed, day, period in CASES:
        if period:
            continue
        row = read(folder/f's{seed}_day{day}_p0.json')
        require((row['seed'], row['day'], row['period']) == (seed,day,0), 'Wrong case')
        for arm in ARMS:
            if arm in 'AB':
                cases[day][f's{seed}_{arm}_mean'] = matrix(row['means'][arm])
            cases[day][f's{seed}_{arm}_sample'] = matrix(row['samples'][arm][0])
    return cases


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--physics-from', type=Path)
    parser.add_argument('--reuse-references', type=Path)
    args = parser.parse_args()
    if args.reuse_references and not args.physics_from:
        parser.error('Reference reuse requires --physics-from')
    out = args.output.resolve()
    if ROOT.resolve() not in out.parents:
        parser.error(f'Use a new directory below {ROOT}')
    folder = (args.physics_from or ROOT/'completed').resolve()
    cases = selected(folder)
    out.mkdir(parents=True, exist_ok=False)
    info = identity()
    info.update(score_summary_sha256=SCORES_SHA, archive_only=True,
                driver_sha256=digest(Path(__file__)))
    if args.physics_from is None:
        save(out/'identity.json', info)
        rows = [read(folder/('s%d_day%d_p%d.json' % t)) for t in CASES]
        save(out/'historical_metrics.json', summarize(rows))
        return
    from .urban_score_physics import run_physics
    del info['new_physical_gs']
    info.update(planned_gs=26, replay_code_sha256=digest(Path(__file__).with_name('urban_score_physics.py')))
    save(out/'identity.json', info)
    run_physics(out, cases, args.reuse_references)


if __name__ == '__main__':
    main()
