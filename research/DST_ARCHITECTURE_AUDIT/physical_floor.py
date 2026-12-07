"""Rebuild demand A and its ingress, then bound full-chain latency with solo resources.

The A/GA comparison uses the 168-window, seed-20261113 static GA matrix at
f5b7740140e73354e92c17606c485024316cd22d, in
runs/results/comparison_evaluation/static_placement/public/GA.seed20261113.json.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from edge_d._engine.edge_rl.physics import Simulator
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from scripts import exp115_train
from scripts.prepare_joint_inputs import prepare


GA_MATRIX = (
    '87498a4b326c8e710747000907450a5900698e7a176902fd0242ca7b0262ca78'
    '164b8ef106458a718d4a8e6312672e5110608a610671081137650a590f6b8e9f'
    '024d8a73824d8e2507454ec0964b8a71124d8e55254b0afd04410a6386428a6d'
    '966a0e6106408a590043ca41ab23ea63'
)
REQUEST_IDENTITY = 'b6eedb086df2c6357a149aa0421d402cda5af13a2631d32337f49f35392099f9'
PERIOD_IDENTITY = '8ca8b8cfdbaa3d5a4f61e6f33c77057e8d5e1e1a68ad547ddc7c430fcba9ff98'


class IngressSimulator(Simulator):
    """The first ready() follows the last wireless bit, before any D/S/T choice."""

    def ready(self, request, previous=None):
        request.first_ready = self.now
        self.settle_activity()
        self.active_requests -= 1


def decode_matrix(packed, shape):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8))
    return bits.reshape(shape).astype(bool)


def read_evaluation(directory):
    if (directory / 'flows.json').exists():
        hashes = json.loads((directory / 'flows.json').read_bytes())['external_step_hashes']
        stream = (directory / 'periods.jsonl').open(encoding='utf-8')
    else:
        hashes = json.loads((directory / 'flow_hashes.json').read_bytes())
        stream = gzip.open(directory / 'settled_periods.jsonl.gz', 'rt', encoding='utf-8')
    fields = ('period', 'active_matrix', 'censored', 'drops', 'e2e_penalized', 'requests')
    with stream:
        rows = [{key: row[key] for key in fields} for row in map(json.loads, stream)]
    return rows, hashes


def bounds(evaluation=None):
    prepare()
    case = exp115_train.make_case(20261113, 'test', 0, h=168)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    with TemporaryDirectory() as temporary:
        native.ROOT = Path(temporary)
        native.install('multi')
        env = native._world(case, candidate)
    world = env.w
    shape = (world.c.k, world.c.n)
    historical = decode_matrix(GA_MATRIX, shape)
    sim = IngressSimulator(world, historical, scheduler=None, collect=False)
    hashes = []
    periods = []
    for tick in range(168):
        start, end = 24.0 * tick, 24.0 * (tick + 1)
        arrivals = world.arrivals(start, end, None)
        sim.add_arrivals(arrivals)
        sim.run_until(end)
        periods.extend([tick] * len(arrivals))
        hashes.append(native.c.r.fp([[int(a.user), int(a.access), int(a.service),
                                      round(a.time - start, 9)] for a in arrivals]))
        if tick + 1 < 168:
            world.advance()
            world.t = end
    sim.run_until(end + env.tail)
    assert sim.active_requests == 0 and all(r.first_ready is not None for r in sim.requests)
    ledger = [[r.id, int(r.arrival.user), r.arrival.time, int(r.arrival.service),
               int(r.arrival.access)] for r in sim.requests]
    identity = native.c.r.fp(ledger)
    period_identity = hashlib.sha256('\n'.join(hashes).encode()).hexdigest()
    if identity != REQUEST_IDENTITY or period_identity != PERIOD_IDENTITY:
        raise ValueError('Physical arrivals differ from the published formal A and historical GA runs')
    access = np.array([r.arrival.access for r in sim.requests])
    service = np.array([r.arrival.service for r in sim.requests])
    period = np.array(periods)
    upload = np.array([r.first_ready - r.arrival.time for r in sim.requests])
    stages = np.array([chain[0] for chain in world.c.services])
    solo_upload = world.stages[stages[service], 1] / world.nodes[access, 3]
    ingress_queue = upload - solo_upload
    if (ingress_queue < -1.e-8).any():
        raise ValueError('Wireless residence below isolated upload time')
    lower = {}
    for label, matrix in [('all_nodes', np.ones(shape, dtype=bool)), ('static_ga', historical)]:
        lower[label] = solo_delay_bounds(world, matrix)[access, service] + ingress_queue

    if evaluation:
        rows, saved_hashes = read_evaluation(evaluation)
        if (len(rows) != 168 or saved_hashes != hashes
                or any(row['censored'] or row['drops'] for row in rows)
                or [row['period'] for row in rows] != list(range(1, 169))):
            raise ValueError('Layout-specific bound requires a matching, completely scored formal A run')
        masks = [decode_matrix(row['active_matrix'], shape) for row in rows]
        bounded = np.empty(len(ledger))
        for tick, mask in enumerate(masks):
            # All requests here finished by end+8; some could use the next layout.
            eligible = mask | masks[min(tick + 1, len(masks) - 1)]
            members = period == tick
            by_origin_service = solo_delay_bounds(world, eligible)
            bounded[members] = by_origin_service[access[members], service[members]] + ingress_queue[members]
            if (members.sum() != rows[tick]['requests']
                    or bounded[members].mean() > rows[tick]['e2e_penalized'] + 1e-8):
                raise AssertionError('Cohort lower bound exceeds its observed mean')
        lower['recorded_layouts'] = bounded

    def milliseconds(values):
        return dict(mean_ms=float(1000 * values.mean()), p99_ms=float(1000 * np.quantile(values, .99)))

    if np.any(lower['static_ga'] + 1.e-8 < lower['all_nodes']):
        raise ValueError('Restriction reduced an isolated lower bound')
    return dict(requests=len(ledger), case=case['id'], periods=168, request_identity=identity,
                period_hashes_sha256=period_identity, ga_replicas=int(historical.sum()),
                wireless_residence=milliseconds(upload), wireless_solo=milliseconds(solo_upload),
                bounds={label: milliseconds(delays) for label, delays in lower.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path,
                        help='Frozen A directory from evaluate_policy_ablation or joint_compare_frozen/policy_NN')
    args = parser.parse_args()
    print(json.dumps(bounds(args.evaluation), ensure_ascii=False, indent=2))
