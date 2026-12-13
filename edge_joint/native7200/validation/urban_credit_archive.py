"""Read the sealed position contrasts. No simulator, fitting or policy calls."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..paths import RESULTS
from .environment_b import table
from .environment_b_pair import require
from .urban_graph_history import _sealed


ARCHIVE = RESULTS / 'URBAN_D_POSITION_20261213'
RECEIPT = '1e3ae79033e1624f41891055b972e1f98b030c81f511849ce82cd79a1de90286'
PAIRS = ('CQ', 'NQ', 'JQ', 'UQ', 'JC', 'JN', 'JU')


def _contrast(before, after):
    require(before.shape == after.shape and before.dtype == after.dtype == bool
            and before.ndim == 2 and before.any(1).all(), 'Bad matrix domain')
    dx = after.astype(np.int8) - before.astype(np.int8)
    require(not dx.sum(axis=1).any(), 'Different stage counts')
    return dx.flatten(), int((dx > 0).sum()), int(dx.any(axis=1).sum())


def _geometry(rows):
    """Rows represent interventions, columns represent stage-host cells."""
    design = np.stack(rows)
    rank = int(np.linalg.matrix_rank(design))
    return dict(rank=rank, columns=design.shape[1], nullity=design.shape[1]-rank,
                touched=int(design.any(0).sum()))


def _stats(pairs):
    # This key counts a comparison once even if its reverse appears elsewhere.
    unique = {(r['request_sha256'], *sorted((r['before_sha256'], r['after_sha256'])))
              for r in pairs if r['moved']}
    moved = [r['moved'] for r in pairs]
    multi = sum(n > 1 for n in moved)
    return dict(contrasts=len(moved), unique_nonzero=len(unique), identical=moved.count(0),
                multi_move=multi, multi_fraction=multi/len(moved), single_move=moved.count(1),
                multi_stage=sum(r['changed_stages'] > 1 for r in pairs),
                min_moved=min(moved), max_moved=max(moved),
                positive=sum(r['reward_gain'] > 1e-9 for r in pairs),
                negative=sum(r['reward_gain'] < -1e-9 for r in pairs))


def _verified(row, ledger, packed, info):
    main, tail = info['records']
    require(not main['tail'] and tail['tail'] and
            (row['day'], row['key'], row['arrived'], row['tail_requests'],
             row['request_sha256'], row['main_external_sha256']) ==
            (info['day_offset'], info['key'], main['count'], tail['count'],
             info['abi_sha256'], main['sha256']), 'Wrong physical request stream')
    require(row['gs'] == 1 and row['arrived'] == row['completed']+row['timeouts']
            and row['pending_target'] == row['switch'] == row['changes'] == 0
            and all(row[k] == ledger[k] for k in ('gs', 'arm', 'arrived', 'completed',
                'timeouts', 'holding', 'switch', 'reward_raw', 'penalized_ms', 'replicas',
                'terminal_sha256')), 'Physical ledger mismatch')
    ms = (row['completed']*row['completed_ms']+11500*row['timeouts'])/row['arrived']
    require(abs(ms-row['penalized_ms']) < 1e-7
            and abs(row['reward_raw']+.01*ms+row['holding']+row['switch']) < 1e-8,
            'Penalty or reward mismatch')
    x = np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8)).reshape(28,32).astype(bool)
    require(x.any(1).all() and x.sum()==row['replicas'] and sha256(x).hexdigest()==row['matrix_sha256'],
            'Wrong physical matrix')
    return x


def _pair(day, seed, mode, code, rows, matrices, old):
    a, b = code
    challenger, baseline = rows[a], rows[b]
    dx, moved, stages = _contrast(matrices[b], matrices[a])
    gain = challenger['reward_raw'] - baseline['reward_raw']
    saved = baseline['penalized_ms'] - challenger['penalized_ms']
    fee = baseline['holding'] - challenger['holding']
    require(abs(gain-.01*saved-fee) < 1e-8 and all(abs(v-float(old[k]))<1e-8 for k,v in
            (('reward_gain',gain), ('saved_ms',saved), ('holding_saved',fee)))
            and (moved == 0) == (old['same_matrix']=='True'), 'Wrong paired difference')
    if not moved:
        require(abs(gain)<1e-9 and baseline['terminal_sha256']==challenger['terminal_sha256'],
                'Same deployment but different outcome')
    return dx, dict(day=day, seed=seed, mode=mode, pair=code, moved=moved,
                    changed_stages=stages, reward_gain=gain, saved_ms=saved, holding_saved=fee,
                    before_reward=baseline['reward_raw'], after_reward=challenger['reward_raw'],
                    request_sha256=baseline['request_sha256'], before_sha256=baseline['matrix_sha256'],
                    after_sha256=challenger['matrix_sha256'])


def audit(out: Path):
    """Measure identifiability conditional on row counts, never infer a cell label."""
    seal = json.loads(_sealed(ARCHIVE/'receipt.json', RECEIPT))
    hashes = seal['evidence']

    def read(name):
        return json.loads(_sealed(ARCHIVE/name, hashes[name]))

    physical = read('physical/physical.json')
    require(physical['status']=='PASS' and physical['commit']==seal['physical']
            and physical['source']==seal['source'] and physical['training_updates']==0
            and physical['plan_sha256']==hashes['plan/plan.json'], 'Archive identity')
    manifest = read('plan/plan.json')
    require(manifest['status']=='verified' and all(hashes['plan/'+k]==v
            for k,v in manifest['hashes'].items()), 'Plan drift')
    index = {(r['day'],r['arm']):r for r in physical['rows']}
    file = 'physical/pairs.csv'
    original = list(csv.DictReader(_sealed(ARCHIVE/file, hashes[file]).decode().splitlines()))
    recorded = {(int(r['day']),int(r['seed']),r['mode'],r['pair']):r for r in original}
    require(len(index)==len(physical['rows'])==physical['gs']==42 and len(recorded)==len(original)==56,
            'Missing or duplicate records')

    details, groups, days, pooled = [], [], {}, []
    for day,key in ((23,20270211),(26,20270212)):
        folder = f'physical/physics/{key}/'
        info, plans = read(folder+'input.json'), read(folder+'plans.json')
        _verified(index[day,'ref'], read(folder+'ref.jsonl'), plans['ref'][0], info)
        daily = []
        for seed in (13,14):
            for mode in ('mean','sample'):
                plan = read(f'plan/s{seed}_{day}_{mode}.json')
                require((plan['day'],plan['key'],plan['seed'],plan['mode'])==(day,key,seed,mode),
                        'Plan identity')
                rows, matrices, dxs = {}, {}, []
                for arm in 'QCNJU':
                    name = f's{seed}_{arm}_{mode}'
                    rows[arm] = index[day,name]
                    (packed,) = plans[name]
                    item = plan['layouts'][arm]
                    require(item['arm']==name and item['matrix_hex']==packed
                            and item['matrix_sha256']==rows[arm]['matrix_sha256'], 'Deployment drift')
                    matrices[arm] = _verified(rows[arm], read(folder+name+'.jsonl'), packed, info)
                counts = {}
                for code in PAIRS:
                    dx, r = _pair(day,seed,mode,code,rows,matrices,recorded[day,seed,mode,code])
                    details.append(r)
                    dxs.append(dx)
                    if code.endswith('Q'):
                        require(plan['layouts'][code[0]]['replaced']==r['moved'], 'Wrong move count')
                        counts['moved_'+code[0]] = r['moved']
                shape = _geometry(dxs[:4])
                unique = len({v['matrix_sha256'] for v in rows.values()})
                require(shape['rank']==_geometry(dxs)['rank'] < unique, 'Derived pairs added rank')
                groups.append(dict(day=day,seed=seed,mode=mode,unique_layouts=unique,
                                   max_differences=unique-1,**counts,**shape))
                daily.extend(dxs[:4])
        days[str(day)] = dict(request_sha256=info['abi_sha256'],**_geometry(daily))
        pooled.extend(daily)

    table(out/'archive_pairs.csv', details)
    table(out/'archive_groups.csv', groups)
    vs_q = [r for r in details if r['pair'].endswith('Q')]
    return dict(receipt_sha256=RECEIPT, physical_windows=len(index), groups=len(groups),
                request_streams=len({r['request_sha256'] for r in details}),
                unique_layouts=len({r['after_sha256'] for r in vs_q}|{r['before_sha256'] for r in vs_q}),
                unique_day_layouts=len({(d,r['matrix_sha256']) for (d,a),r in index.items() if a!='ref'}),
                all_pairs=_stats(details), vs_q=_stats(vs_q), by_day=days,
                pooled_rank=_geometry(pooled)['rank'], sum_group_ranks=sum(r['rank'] for r in groups))
