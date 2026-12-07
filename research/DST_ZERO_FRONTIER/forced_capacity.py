"""Certify throughput bottlenecks in a fixed placement from its compulsory CPU work."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


def minimum_unfinished(counts, work, excess):
    """Minimum number of requests needed to account for work exceeding the available CPU time."""
    left = max(0., excess - 1e-7)
    missed = 0
    for service in np.argsort(-work):
        if left <= 0:
            break
        # Removing a request credits its entire compulsory work even if it has partly executed.
        if work[service] <= 0:
            break
        count = min(int(counts[service]), math.ceil(left / work[service]))
        missed += count
        left -= count * work[service]
    if left > 1e-7:
        raise AssertionError('Cohort workload does not cover overload')
    return missed


def certificate(reference, layout, resources, periods):
    design = json.loads(layout.read_bytes())
    original = json.loads((reference / 'registration.json').read_bytes())
    if design['case'] != original['case'] or not 1 <= periods <= 168:
        raise ValueError('Case or evaluation horizon mismatch')
    data = json.loads(resources.read_bytes())
    rates = np.array([n['original_cpu'] for n in data['nodes']])
    stage = np.array([s['original_cpu'] for s in data['stages']])
    chains = data['chains']
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(design['matrix']), dtype=np.uint8)).reshape(len(stage), len(rates))
    if not matrix.any(axis=1).all() or matrix.sum() != design['replicas']:
        raise ValueError('Expected a complete, covered deployment')
    available = np.array([[n['available_ram'], n['available_ssd']] for n in data['nodes']])
    sizes = np.array([[s['ram'], s['ssd']] for s in data['stages']])
    used = matrix.T @ sizes
    cost = data['cost']
    episode_price = ((used / available).sum() * cost['resource_normalizer'] / len(rates)
                     * (168 * cost['holding_weight'] + cost['switch_weight']))
    if np.any(used > available + 1e-8) or abs(design['price'] - episode_price) > 1e-8:
        raise ValueError('Resource capacity or full-horizon price disagrees with placement')
    exclusive = matrix * (matrix.sum(axis=1, keepdims=True) == 1)
    # CPU seconds per request of each service that must run on each individual machine.
    seconds = np.vstack([(stage[chain, None] * exclusive[chain]).sum(axis=0) / rates for chain in chains])
    by_window = np.zeros((168, len(chains)), dtype=np.int64)
    pack = struct.Struct('<QQIIdI').pack
    digest = hashlib.sha256()
    with gzip.open(reference / 'requests.jsonl.gz', 'rt') as src:
        for line in src:
            r = json.loads(line)
            digest.update(pack(r['id'], r['user'], r['access'], r['service'], r['arrival'], r['period']))
            if not (24 * (r['period'] - 1) <= r['arrival'] < 24 * r['period'] and r['score_deadline'] == 24 * r['period'] + 8):
                raise ValueError('Original arrival or physical score horizon differs')
            by_window[r['period'] - 1, r['service']] += 1
    identity = digest.hexdigest()
    if identity != json.loads((reference / 'flows.json').read_bytes())['request_identity_sha256']:
        raise ValueError('Native request ledger hash mismatch')
    counts = by_window[:periods].sum(axis=0)
    compulsory = counts @ seconds
    horizon = 24 * periods + 8
    hosts = []
    for node in np.flatnonzero(compulsory > 0):
        required = float(compulsory[node])
        stages = np.flatnonzero(exclusive[:, node])
        executions = sum(int(counts[data['stages'][k]['service']]) for k in stages)
        hosts.append(dict(node=int(node), exclusive_stages=stages.tolist(), executions=executions,
                          capacity=float(rates[node]), required_cpu_seconds=required,
                          min_cpu_overflow_seconds=max(0., required - horizon),
                          min_not_finished=minimum_unfinished(counts, seconds[:, node], required - horizon),
                          cpu_seconds_per_request=seconds[:, node].tolist()))
    return dict(case=design['case'], price=design['price'], replicas=design['replicas'],
                reference_request_sha256=identity, periods=periods, offered_requests=int(counts.sum()),
                service_counts=counts.tolist(), evaluation_seconds=24 * periods, last_score_deadline=horizon,
                min_not_finished=max((host['min_not_finished'] for host in hosts), default=0), hosts=hosts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--layout', type=Path, required=True)
    p.add_argument('--resources', type=Path, default=Path('configs/frozen/EXP114/resource_tables.json'))
    p.add_argument('--periods', type=int, default=168)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = certificate(args.reference, args.layout, args.resources, args.periods)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(result['min_not_finished'], 'requests cannot finish by', result['last_score_deadline'], 'seconds')
