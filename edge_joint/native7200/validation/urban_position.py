"""Read sealed placement comparisons without regenerating or installing actions."""
import json

import numpy as np

from ..paths import RESULTS
from .environment_b import dump
from .environment_b_design import legal
from .environment_b_pair import require
from .urban_credit_archive import ARCHIVE as ROOT, RECEIPT
from .urban_graph_history import STUDY, RECEIPT_SHA, _sealed
from .urban_position_paths import MODES, Paths
from .urban_profile import city_profile
from .urban_review import CASES, HARDWARE
from .urban_score_audit import digest, matrix, read

PREVIOUS = RESULTS/'URBAN_D_DENSITY_20261213'
LOCK = 'f496e0866d3749273a0b2f9a0f07dc45756a2b317d0c974401c6154c578597a6'
ARMS = 'Q'+MODES
GROUPS = [(s, mode) for s in (13, 14) for mode in ('mean','sample')]
BUDGET = 42


def inputs():
    evidence = json.loads(_sealed(ROOT/'receipt.json', RECEIPT))['evidence']
    src = json.loads(_sealed(ROOT/'plan/identity.json', evidence['plan/identity.json']))
    src['locked_plan'] = evidence['plan/plan.json']
    seals = json.loads(_sealed(PREVIOUS/'receipt.json', LOCK))['evidence']
    city = city_profile()
    receipt = json.loads(_sealed(STUDY/'receipt.json', RECEIPT_SHA))
    keys = receipt['hashes']
    base = str(HARDWARE)+'/scenario.json'
    require(city == json.loads(_sealed(STUDY/base, keys[base])), 'Different city')
    return src, city, receipt, seals


def history(city, receipt, day, key):
    (past,) = [(d, k) for d,k,t,v in city['urban']['reference_and_test'] if (t,v)==(day,key)]
    name = f'{HARDWARE}/prior_{past[0]}.json'
    prior = json.loads(_sealed(STUDY/name, receipt['hashes'][name]))
    require((prior['reference_day'], prior['reference_key']) == past and past[0]<day, 'History drift')
    counts = np.array(prior['counts_by_ap'][0], dtype=np.int64)
    return counts, dict(day=past[0], key=past[1], counts=counts.tolist(),
                        input_sha256=prior['sha256'][0], file_sha256=receipt['hashes'][name])


def select(folder, src, hw, seals):
    manifest = read(folder/'plan.json')
    expected = {'identity.json', 'positions.csv'} | {
        f's{s}_{d}_{m}.json' for d,_ in CASES for s,m in GROUPS}
    require(manifest['status']=='verified' and manifest['groups']==8 and manifest['layouts']==40
            and set(manifest['hashes'])==expected and all(digest(folder/p)==v
            for p,v in manifest['hashes'].items()), 'Incomplete or changed position audit')
    require(digest(folder/'plan.json') == src['locked_plan'] and
            read(folder/'identity.json')['source_sha256']==src['source_sha256'], 'Study source drift')
    cases = {}
    for day, key in CASES:
        cases[day] = {}
        for seed, mode in GROUPS:
            group = read(folder/f's{seed}_{day}_{mode}.json')
            require((group['day'],group['key'],group['seed'],group['mode'])==(day,key,seed,mode)
                    and set(group['layouts'])==set(ARMS), 'Unregistered case')
            name = f'check/s{seed}_day{day}_p0.json'
            original = json.loads(_sealed(PREVIOUS/name, seals[name]))['Q'][int(mode=='sample')]
            q = matrix(original)
            require(group['scores']==original['latent_sha256'] and group['draw']==original.get('key')
                    and np.array_equal(matrix(group['layouts']['Q']),q), 'Different Q source')
            for a, item in group['layouts'].items():
                x = matrix(item)
                require(legal(x,hw) and np.array_equal(q.sum(1),x.sum(1))
                        and item['arm']==f's{seed}_{a}_{mode}' and item['q_gap_units']>=0,
                        'Physical support or score mismatch')
                cases[day][item['arm']] = x
    return cases


def pairs(rows):
    index = {(r['day'],r['arm']):r for r in rows}
    require(len(index)==len(rows)==BUDGET, 'Duplicate or missing replay')
    for day, key in CASES:
        for seed, mode in GROUPS:
            for a,b in ('CQ','NQ','JQ','UQ','JC','JN','JU'):
                t,r = [index[day,f's{seed}_{k}_{mode}'] for k in (a,b)]
                require(t['key']==r['key']==key and all(t[k]==r[k] for k in (
                    'request_sha256','main_external_sha256','arrived','replicas')), 'Unpaired input')
                gain = r['penalized_ms']-t['penalized_ms']
                ok = (gain >= 10 and t['reward_raw']>r['reward_raw'] and t['timeouts']<=r['timeouts']
                      and None not in (t['p99_completed_ms'],r['p99_completed_ms'])
                      and t['p99_completed_ms']<=r['p99_completed_ms'])
                yield dict(day=day,seed=seed,mode=mode,pair=a+b,passed=ok,saved_ms=gain,
                           same_matrix=t['matrix_sha256']==r['matrix_sha256'],
                           reward_gain=t['reward_raw']-r['reward_raw'],
                           timeout_delta=t['timeouts']-r['timeouts'],
                           p99_delta_ms=None if None in (t['p99_completed_ms'],r['p99_completed_ms'])
                           else t['p99_completed_ms']-r['p99_completed_ms'],
                           **{k+'_saved':r[k]-t[k] for k in
                              ('cpu','wireless','access','inter','penalty','holding')})
