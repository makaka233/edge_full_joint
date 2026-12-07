"""Independently replay accounting and compare each realized request with a native ledger."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def verify(episode, reference, resources):
    root = episode.parent
    design = read(root / 'designs.json')
    source = read(reference / 'registration.json')
    if design['case'] != source['case']:
        raise ValueError('The native ledger is for another case')
    name = episode.name.split('_')[0]
    selected = design['matrices'][name]
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(selected['hex']), dtype=np.uint8)).reshape(28, 32)
    catalog = read(resources)
    capacity = np.array([[row['available_ram'], row['available_ssd']] for row in catalog['nodes']])
    size = np.array([[row['ram'], row['ssd']] for row in catalog['stages']])
    usage = matrix.T @ size
    if np.any(usage > capacity + 1e-8) or not matrix.any(axis=1).all():
        raise ValueError('The final design exceeds available resources or has a missing stage')

    flows = read(episode / 'flows.json')
    if flows != read(reference / 'flows.json') or len(flows['external_step_hashes']) != 168:
        raise ValueError('External arrivals or fingerprints differ')
    periods = [json.loads(line) for line in (episode / 'periods.jsonl').read_bytes().splitlines()]
    actions = [row['action'] for row in periods]
    if actions != ['BOOTSTRAP'] + ['KEEP'] * 167:
        raise ValueError('The static design was not held for all 168 windows')
    for row in periods:
        if selected['hex'] != row['active_matrix'] or selected['hex'] != row['candidate_matrix']:
            raise ValueError('The realized layout differs from the registered design')
    metrics = read(episode / 'metrics.json')
    cost = catalog['cost']
    footprint = (usage / capacity).sum() * cost['resource_normalizer'] / len(capacity)
    holding = footprint * cost['holding_weight']
    charge = 168 * holding + footprint * cost['switch_weight']
    np.testing.assert_allclose([row['holding_cost'] for row in periods], holding, rtol=0, atol=1e-12)
    np.testing.assert_allclose([selected['fee'], metrics['total']], charge, rtol=0, atol=1e-10)

    keys = ('id', 'user', 'access', 'service', 'arrival', 'period')
    digest = hashlib.sha256()
    pack = struct.Struct('<QQIIdI').pack
    delays = []
    unfinished = 0
    with gzip.open(episode / 'requests.jsonl.gz', 'rt') as actual, gzip.open(reference / 'requests.jsonl.gz', 'rt') as expected:
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            new, original = json.loads(left), json.loads(right)
            identity = tuple(new[k] for k in keys)
            if identity != tuple(original[k] for k in keys):
                raise ValueError(f'Pairing mismatch at ledger row {i}')
            digest.update(pack(*identity))
            delays.append(new['penalized_e2e_seconds'])
            unfinished += new['finish'] is None
    if len(delays) != metrics['requests'] or digest.hexdigest() != flows['request_identity_sha256']:
        raise ValueError('Request count or identity digest disagrees with ledger')
    np.testing.assert_allclose([np.mean(delays), np.percentile(delays, 99), np.mean([r['reward_raw'] for r in periods])],
                               [metrics['task_penalized'], metrics['p99'], metrics['reward']], rtol=0, atol=1e-12)
    safety = dict(severe=sum(r['reward_raw'] <= -20 for r in periods), terminal=unfinished,
                  censored=sum(r['censored'] for r in periods), dropped=sum(r['drops'] for r in periods))
    if safety != {key: metrics[key] for key in safety}:
        raise ValueError('Published safety counts disagree with original ledgers')
    return dict(requests=len(delays), request_identity_sha256=digest.hexdigest(), total=charge,
                mean_ms=metrics['task_penalized'] * 1000, p99_ms=metrics['p99'] * 1000, reward=metrics['reward'],
                safety=safety)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--resources', type=Path, default=Path('configs/frozen/EXP114/resource_tables.json'))
    args = p.parse_args()
    print(json.dumps(verify(args.episode, args.reference, args.resources), indent=2))
