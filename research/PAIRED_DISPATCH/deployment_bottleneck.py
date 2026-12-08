"""Measure hardware and tariff constraints in frozen, common-scheduler placement rollouts."""
import argparse
import csv
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, switch_cost
from research.DST_ARCHITECTURE_AUDIT.physical_floor import decode_matrix
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare
from . import opportunity

DESIGNS = ('cap6', 'cap10.5', 'cap13.5', 'capacity')


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_replays(root, case):
    spec = next(x for x in opportunity.PROTOCOL['blind'] if x[2] == case)
    cache = {}
    for name in DESIGNS[2:]:
        opportunity.evaluate(root, spec, 'blind', name, name, 'fixed', cache)


def resource_counts(env, matrix, cap):
    """Count all legal additions and one-for-one swaps, retaining every stage and node limit."""
    usage = matrix.T @ env.spec
    free = env.capacity - usage
    if free.min() < -1e-8 or not matrix.any(axis=1).all():
        raise ValueError('Archived layout is infeasible on the original infrastructure')
    fraction = usage / env.capacity
    rate = (168 * env.cost['holding_weight'] + env.cost['switch_weight']) * env.cost['resource_normalizer'] / env.N
    prices = rate * (env.spec[:, None, :] / env.capacity[None, :, :]).sum(axis=2)
    paid = float(prices[matrix].sum())
    marginal = cap - paid
    if marginal < -1e-8:
        raise ValueError('Opening layout exceeds its design tariff limit')
    missing_k, missing_n = np.nonzero(~matrix)
    present_k, present_n = np.nonzero(matrix)
    add_fits = np.all(env.spec[missing_k] <= free[missing_n] + 1e-8, axis=1)
    add_price = prices[missing_k, missing_n]
    within_cap = add_price <= marginal + 1e-8
    stage_count = matrix.sum(axis=1)
    swaps = 0
    swaps_within_cap = 0
    same_stage_within_cap = 0
    for k, n in zip(present_k, present_n, strict=True):
        # Removing a singleton stage requires restoring it at the new host.
        stage_remains = (stage_count[k] > 1) | (missing_k == k)
        free_after_removal = free[missing_n] + (missing_n == n)[:, None] * env.spec[k]
        legal = stage_remains & (env.spec[missing_k] <= free_after_removal + 1e-8).all(axis=1)
        affordable = legal & (add_price - prices[k, n] <= marginal + 1e-8)
        swaps += int(legal.sum())
        swaps_within_cap += int(affordable.sum())
        same_stage_within_cap += int((affordable & (missing_k == k)).sum())
    expected = 168 * env.cost['holding_weight'] * footprint(env, matrix) + switch_cost(env, np.zeros_like(matrix), matrix)
    if not np.isclose(paid, expected):
        raise ValueError('Componentwise tariff differs from the actual native charge')
    return dict(replicas=int(matrix.sum()), possible_slots=matrix.size, singleton_stages=int((stage_count == 1).sum()),
                tariff=paid, study_cap=None if np.isinf(cap) else cap,
                cap_slack=None if np.isinf(cap) else marginal,
                ram_mean_fraction=fraction[:, 0].mean(), ram_peak_fraction=fraction[:, 0].max(),
                ssd_mean_fraction=fraction[:, 1].mean(), ssd_peak_fraction=fraction[:, 1].max(),
                hardware_legal_additions=int(add_fits.sum()),
                hardware_and_tariff_legal_additions=int((add_fits & within_cap).sum()),
                nodes_with_a_hardware_legal_addition=len(set(missing_n[add_fits])),
                hardware_legal_one_for_one_swaps=swaps, hardware_and_tariff_legal_swaps=swaps_within_cap,
                same_stage_relocations_within_cap=same_stage_within_cap)


def source_dir(original, root, split, case, design):
    if split == 'blind' and design in DESIGNS[2:]:
        return root / split / str(case) / design
    name = {'cap6': 'fixed_selected', 'cap10.5': 'fixed_cap10.5'}[design] if split == 'blind' else design
    return original / split / str(case) / name


def compare(original, root, training_only):
    catalog, changes, summary, provenance = [], [], {}, {}
    settings = native.read('runs/results/EXP112/protocol.json')['candidate']
    splits = [('train', opportunity.PROTOCOL['training'])]
    if not training_only:
        splits.append(('blind', opportunity.PROTOCOL['blind']))
    for split, cases in splits:
        for seed, part, case in cases:
            env = native.world(exp115_train.make_case(seed, part, case, h=168), settings)
            prior = None
            reference = None
            episode_identity = None
            results = []
            for design in DESIGNS:
                folder = source_dir(original, root, split, case, design)
                s = json.loads((folder / 'summary.json').read_text())
                with (folder / 'windows.csv').open(newline='') as f:
                    windows = list(csv.DictReader(f))
                identities = [(r['period'], r['requests'], r['external_sha256'], r['request_sha256']) for r in windows]
                this_identity = (s['trace'],s['external'],s['requests'])
                if reference is None:
                    reference = identities
                    episode_identity = this_identity
                observed_external = hashlib.sha256('\n'.join(r['external_sha256'] for r in windows).encode()).hexdigest()
                if (identities != reference or this_identity != episode_identity or s['external'] != observed_external
                        or [int(r['period']) for r in windows] != list(range(1,169))
                        or s['requests'] != sum(int(r['requests']) for r in windows)
                        or s['design'] != design or s['mode'] != 'fixed' or s['changed'] != 0
                        or not all(r['matrix'] == s['initial_matrix'] for r in windows)
                        or any(r['action'] != 'KEEP' for r in windows[1:])):
                    raise ValueError(f'Physical match or static placement failed in {folder}')
                if (s['severe'] != sum(float(r['raw_reward']) <= -20 for r in windows)
                        or s['censored'] != sum(int(r['censored']) for r in windows)
                        or s['dropped'] != sum(int(r['dropped']) for r in windows)):
                    raise ValueError(f'Physical safety counts failed in {folder}')
                matrix = decode_matrix(s['initial_matrix'], (env.K, env.N))
                if prior is not None and np.any(prior & ~matrix):
                    raise ValueError('The budget ladder was expected to contain nested opening matrices')
                prior = matrix
                cap = np.inf if design == 'capacity' else float(design[3:])
                stat = resource_counts(env, matrix, cap)
                fees = np.array([float(r['holding']) + float(r['switch']) for r in windows])
                delays = np.array([float(r['penalized_ms']) / 1000 * env.cost['delay_weight'] for r in windows])
                raw = np.array([float(r['raw_reward']) for r in windows])
                np.testing.assert_allclose(raw, -fees-delays, atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose([s['fee'], stat['tariff'], s['reward']], [fees.sum(),fees.sum(),raw.mean()])
                catalog.append(dict(case=case, split=split, design=design, requests=s['requests'],
                                    reward=raw.mean(), mean_ms=s['mean_ms'], p99_ms=s['p99_ms'],
                                    raw_delay_cost=delays.mean(), raw_fee_cost=fees.mean(),
                                    severe=s['severe'], censored=s['censored'], dropped=s['dropped'],terminal=s['terminal'],**stat))
                results.append(catalog[-1])
                provenance[f'{case}/{design}'] = dict(summary_sha256=checksum(folder/'summary.json'),
                                                       windows_sha256=checksum(folder/'windows.csv'),
                                                       trace=s['trace'], external=s['external'])
            for lo, hi in zip(results, results[1:]):
                benefit = lo['raw_delay_cost'] - hi['raw_delay_cost']
                cost = hi['raw_fee_cost'] - lo['raw_fee_cost']
                gain = hi['reward'] - lo['reward']
                np.testing.assert_allclose(benefit-cost, gain, atol=1e-9)
                changes.append(dict(case=case, split=split, lower=lo['design'], higher=hi['design'],
                                    extra_replicas=hi['replicas']-lo['replicas'], mean_ms_saved=lo['mean_ms']-hi['mean_ms'],
                                    p99_ms_saved=lo['p99_ms']-hi['p99_ms'], raw_delay_gain=benefit,
                                    raw_fee_cost=cost, raw_reward_gain=gain,
                                    break_even_all_tariff_multiplier=benefit/cost))
            best = max(results, key=lambda x: x['reward'])
            summary[case] = dict(best_measured_static=best['design'], raw_reward_span=best['reward']-min(r['reward'] for r in results),
                                 cap10_5_to_best_reward=best['reward']-results[1]['reward'],
                                 cap6_to_best_reward=best['reward']-results[0]['reward'],
                                 latency_span_ms=max(r['mean_ms'] for r in results)-min(r['mean_ms'] for r in results))
    prefix = 'training_' if training_only else ''
    opportunity.csv_rows(root/f'{prefix}layouts.csv',catalog)
    opportunity.csv_rows(root/f'{prefix}marginals.csv', changes)
    opportunity.write_json(root/f'{prefix}summary.json',summary)
    opportunity.write_json(root/f'{prefix}provenance.json',provenance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--replay', type=int, choices=(925,926))
    p.add_argument('--training-only', action='store_true')
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    prepare()
    torch.set_num_threads(1)
    native.install('multi')
    with TemporaryDirectory(dir=root) as tmp, patch.object(exp115_parallel,'plan_guard',lambda _: nullcontext()):
        native.ROOT = Path(tmp) / 'plans'
        if a.replay is not None:
            add_replays(root, a.replay)
        else:
            compare(a.original.resolve(),root,a.training_only)


if __name__ == '__main__':
    main()
