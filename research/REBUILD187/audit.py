"""Audit recorded REBUILD187 results without launching an actor or simulator.

python -B research/REBUILD187/audit.py --sources checkG --verify --training-only
python -B research/REBUILD187/audit.py --sources G1 T1 --limit 32 --training-only
python -B research/REBUILD187/audit.py --sources G1 T1

Supply --dev-steps and --main-steps to require an exact registered schedule.
Otherwise discovered panels for the requested prefix must be complete.
Only shared checkpoints are comparable. The final audit requires the last long evaluation.
"""
import argparse
from functools import lru_cache
from statistics import median
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from simulation.catalog187 import table187

ROOT = PROJECT/'runs'/'results'/'REBUILD187'
REGISTERED_MODE = 14
PERIOD = 7200
SCALE = 2
SEEDS = {'dev': [187811, 187812, 187813], 'main': [187921, 187922, 187923]}
VARIANTS = {'graph': '图网络与前缀交互', 'pair': '线性策略'}
PARTS = ('cpu_s', 'wire_s', 'access_s', 'inherited_age_s')


def read(path):
    return json.loads(path.read_text('utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, context):
    if not condition:
        raise ValueError(f'REBUILD187 audit failed: {context}')


@lru_cache(None)
def font(size, bold):
    for name in ('msyhbd.ttc' if bold else 'msyh.ttc', 'NotoSansSC-VF.ttf',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        try:
            return ImageFont.truetype(name, size*SCALE)
        except OSError:
            continue
    raise RuntimeError('Microsoft YaHei or Noto Sans CJK required for Chinese figures')


def run_mode(meta):
    """Use the recorded mode, optionally checking a single preregistered choice."""
    cfg = meta['config']
    if 'mode' in cfg:
        mode = cfg['mode']
    else:
        require(len(cfg['modes']) == 1, 'expected a single physical mode')
        mode = cfg['modes'][0]
    require(mode in (13,14,15) and meta.get('physical_mode',mode) == mode
            and (REGISTERED_MODE is None or mode == REGISTERED_MODE), 'unexpected background mode')
    return mode


def contract_for(seed, t, mode):
    """Recompute just the public 32-class vector from supply.hpp, no future events."""
    require(mode in (13,14,15), mode)
    bits = (1 << 64)-1
    out = np.zeros(32)
    for j in range(32):
        stream = (int(seed) + 0x173a431b59a1cfdd) & bits
        stream = ((stream ^ (stream >> 30)) * 0xbf58476d1ce4e5b9) & bits
        stream = ((stream ^ (stream >> 27)) * 0x94d049bb133111eb) & bits
        key = (stream ^ (stream >> 31)) ^ ((int(t)*0x9e3779b97f4a7c15+j) & bits)
        key = ((key ^ (key >> 30))*0xbf58476d1ce4e5b9) & bits
        key = ((key ^ (key >> 27))*0x94d049bb133111eb) & bits
        draw = (key ^ (key >> 31)) >> 61
        if draw < (1 if mode == 15 else 2):
            out[j] = 10. if mode == 13 else 30.
    return out


def verify_supply(workers, supply, throttled, changes, contract, location, *, rates=None, total_rate=None):
    """Check each node's ordinary integral, time at low speed and rate-change count."""
    m, work, low_s, events, tenancy = (np.asarray(v,dtype=float) for v in
                                      (workers,supply,throttled,changes,contract))
    require(work.shape[-1:] == (32,) and work.shape == low_s.shape == events.shape == m.shape == tenancy.shape
            and np.isin(m,(8.,12.)).all() and np.isin(tenancy,(0.,2.,10.,30.)).all()
            and np.isfinite(work).all() and np.all((low_s >= 0.) & (low_s <= PERIOD))
            and np.all(np.isfinite(events) & (events == np.floor(events)) & (events >= 0.)),
            (location, 'supply geometry'))
    low = np.where(m == 8, 2.10, 1.90)
    high = low*m
    tolerance = PERIOD*2.e-8
    steady = events == 0.
    variable = tenancy > 0.
    require(np.all((low*PERIOD-tolerance <= work) & (work <= high*PERIOD+tolerance))
            and not low_s[steady].any() and not events[~variable].any(), (location,'capacity bounds'))
    # Public class zero gives constant service at the period average. A positive
    # class may also be constant if the budget equals a capacity endpoint.
    residual = np.where(steady, np.where(variable, np.minimum(abs(work-high*PERIOD),
                        abs(work-low*PERIOD)), 0.), abs(work-high*(PERIOD-low_s)-low*low_s))
    require(np.all(residual <= tolerance), (location, 'supply integral'))
    cycles = np.ceil(events/2.)
    expected = np.maximum(1., low_s/np.maximum(1.,tenancy))
    require(np.all(steady | (abs(cycles-expected) <= .5000001)), (location,'rate changes for contract'))
    if rates is not None:
        require(np.shape(rates) == work.shape and np.all(abs(work-PERIOD*rates) <= tolerance),
                (location, 'recorded capacity by node'))
    if total_rate is not None:
        require(np.all(abs(work.sum(-1)-PERIOD*total_rate) <= 32*tolerance), (location,'aggregate capacity'))
    return float(residual.max())


def recorded(row, z, path):
    x, st, nd = z['action_x'], z['s_stages'], z['s_nodes']
    require(x.shape == (12,22,32) and np.all((x == 0) | (x == 1)) and np.all(x.sum(2)>0)
            and np.all(x.transpose(0,2,1) @ st[:,:,6:8] <= nd[:,:,1:3]), (path, 'physical deployment'))
    seq, lengths = z['action_actions'], z['length']
    require(np.array_equal(lengths, x.sum((1,2))+1) and len(seq) == lengths.sum()
            and np.isfinite(z['action_logp']).all(), (path, 'policy sequence'))
    cursor = 0
    for matrix, size in zip(x, lengths):
        end = cursor+int(size)-1
        require(seq[end] == 704 and np.array_equal(np.sort(seq[cursor:end]), np.flatnonzero(matrix)),
                (path, 'sampled actions do not reconstruct executed matrix'))
        cursor = end+1
    done = z['y_done'].reshape(4,3)
    require(np.all(done[:,-1]) and not done[:,:-1].any() and not z['y_pending'][2::3].any()
            and np.array_equal(z['y_completed'][2::3], z['y_arrived'][2::3]), (path, 'settlement'))
    require(np.all(z['fingerprint'][:,0].reshape(4,3) == z['fingerprint'][:3,0]), (path, 'arrival tape'))
    dwell = z['y_dwell']
    start = row['check']['start_metrics']
    total = float(z['y_delay'][2::3].sum()-4*start['delay'])
    require(close(dwell.sum(1),z['y_cost']) and close(total,row['total_delay_s'])
            and close(float(dwell.sum()+4*start['age']),total)
            and row['arrivals'] == int(z['y_arrived'][2::3].sum())-4*start['completed']
            and row['pending_10k'] == int((z['y_boundary_pending']>10000).sum()), (path,'cost ledger'))


def window(rows):
    n = sum(r['arrivals'] for r in rows)
    def total(k):
        return math.fsum(r[k] for r in rows)
    return dict(first=rows[0]['step'], last=rows[-1]['step'], ms=1000*total('total_delay_s')/n,
                inherited_ms=1000*total('inherited_age_s')/n,
                batch_median_ms=median(r['mean_s']*1000 for r in rows),
                peak=max(r['pending_peak'] for r in rows), severe=sum(r['pending_10k'] for r in rows),
                forced=sum(r['forced'] for r in rows), k=total('mean_k')/len(rows),
                entropy=total('entropy')/len(rows), seconds=total('seconds'))



def draw_seed(s, i, j):
    return int(np.random.SeedSequence([187, s, i, j]).generate_state(1)[0])


def close(x, y):
    return bool(np.allclose(x, y, rtol=3.e-8, atol=1.e-4))


def catalog(meta):
    """Verify the archived physical and observation contract. No native code is loaded."""
    run_mode(meta)
    require(meta['queue_definition'] == 'excess residence above exclusive whole-resource service'
            and meta['served_definition'] == 'work divided by aggregate physical rate',
            'Unexpected resource accounting semantics')
    dll = ROOT/meta['dll']
    require(dll.resolve().parent == ROOT.resolve() and dll.name.startswith('agentd187_')
            and sha(dll) == meta['dll_sha256'], dll)
    manifest = dll.with_suffix('.json')
    require(sha(manifest) == meta['manifest_sha256'], manifest)
    build = read(manifest)
    require(build['sha256'] == meta['dll_sha256'] and build['sources'] == meta['native'], manifest)
    for filename in ('simulation/catalog187.py', 'simulation/edge184/operators.json',
                     'training/flow187.py', 'training/run187.py', 'training/eval187.py',
                     'agents/policy187.py', 'agents/reach178.py'):
        require(sha(PROJECT/filename) == meta['sources'][filename],
                f'Use frozen definitions for {filename}')
    for name in ('edge184/frame.hpp', 'edge185/workload.hpp', 'edge187/engine.cpp', 'edge187/supply.hpp'):
        require(sha(PROJECT/'simulation'/name) == meta['native'][name], name)
    table = table187()
    require(np.all(np.ptp(table, axis=1) == 0.), 'compiler profile must be host-independent')
    require(table.shape == (32, 8) and np.all(np.isfinite(table) & (table > 0)), 'invalid catalog')
    require(hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest()
            == meta['table_sha256'], 'Measured operator table mismatch')
    return table


def batch(row, z, path, stream_factors, signature, carry):
    """Audit the actual asynchronous mode without rewriting the row for older validators."""
    stream, offset = divmod(row['step']-1, 4)
    block, start = row['block'], row['check']['start_metrics']
    require(row['stream'] == stream and block['start'] == 3*offset
            and start['t'] == block['start'] and block['h'] == 3 and block['limit'] == 12
            and row['scored'] == 12, path)
    require(start['arrived']-start['completed'] == start['pending'] >= 0
            and row['new_arrivals'] == row['check']['arrivals']
            and row['inherited'] == 4*start['pending']
            and row['arrivals'] == row['new_arrivals']+row['inherited'] > 0
            and close(row['inherited_age_s'], 4*start['age'])
            and close(row['total_delay_s'], row['request_s']+row['inherited_age_s']), path)
    factor = z['s_factor']
    require(factor.shape == (12, 22, 32) and np.isfinite(factor).all()
            and np.all(factor == factor[0]), (path, 'inconsistent within-batch factors'))
    digest = hashlib.sha256(factor[0].tobytes()).hexdigest()
    require(digest == stream_factors.setdefault(stream, digest), (path, 'factor drift'))
    require(np.array_equal(z['s_t'], 3*offset + np.tile(np.arange(3), 4)), path)
    if offset:
        require(carry is not None and carry[0] == start['pending']
                and np.all(z['s_previous'][::3] == carry[1]), (path, 'continuation'))
    else:
        require(carry is None and start['pending'] == 0 and start['arrived'] == 0, path)
    arrived = z['y_arrived']
    require(np.all(arrived.reshape(4, 3) == arrived[:3])
            and np.array_equal(arrived-z['y_completed'], z['y_pending']), path)
    signature.update(f'{row["mode"]} {row["seed"]} {block["carrier"]} {digest}\n'.encode())
    signature.update(z['fingerprint'][:3, 0].tobytes())
    signature.update(arrived[:3].tobytes())
    for key in ('s_history', 's_valid', 's_nodes', 's_stages', 's_links', 's_alpha', 's_beta',
                's_contract', 'y_windows', 'y_supply', 'y_throttled_s', 'y_rate_changes'):
        values = z[key].reshape(4, 3, -1)
        require(np.all(values == values[0]), (path, 'unmatched external inputs', key))
        signature.update(values[0].tobytes())
    for key in ('s_routes', 'seed', 'category', 'sign'):
        signature.update(z[key].tobytes())

    x, seq, logp = z['action_x'], z['action_actions'], z['action_logp']
    require(np.all((x == 0) | (x == 1)) and logp.shape == seq.shape
            and np.all(logp <= 1e-7) and np.isfinite(z['action_entropy']).all()
            and int(z['action_forced'].sum()) == row['forced']
            and np.allclose(x.sum(2).mean(0), row['copies'])
            and close(x.sum()/12, row['mean_k']), path)
    dwell = z['y_dwell']
    require(dwell.shape == (12, 3024) and np.isfinite(dwell).all()
            and close(dwell[:, :704].sum(), row['cpu_s'])
            and close(dwell[:, 704:2992].sum(), row['wire_s'])
            and close(dwell[:, 2992:].sum(), row['access_s'])
            and close(dwell.sum(), row['request_s'])
            and close(z['y_tail'].sum(), row['tail_s'])
            and int(z['y_boundary_pending'].max()) == row['pending_peak'], path)
    branch = (z['y_delay'][2::3]-start['delay'])/(row['arrivals']/4)
    require(np.allclose(branch, row['individual'], rtol=3e-8, atol=1e-7), path)
    if offset < 3:
        j = 3*block['carrier']+2
        return int(z['y_boundary_pending'][j]), x[j].copy()


def physical_trace(path, row, table, signature, factors, carry):
    """Check full-rate service and excess residence before terminal settlement."""
    start = row['check']['start_metrics']
    with np.load(path, allow_pickle=False) as z:
        recorded(row, z, path)
        continuation = batch(row, z, path, factors, signature, carry)
        x = z['action_x']
        require(z['action_z'].size == 0 and np.all(z['action_logz'] == 0), path)
        # Final CPU completions are request completions. The separately drained
        # population at the final ordinary boundary is absent from stage counters.
        stages = z['s_stages']
        terminal = stages[:, :, 1]+1 == stages[:, :, 2]
        done = z['y_completed'].reshape(4, 3)
        increments = np.diff(done, axis=1, prepend=np.full((4, 1), start['completed'])).reshape(-1)
        drain = z['y_done']*z['y_boundary_pending']
        require(np.all(terminal.sum(1) == 8) and np.all(stages[:, :, 5][terminal] == 0.)
                and np.array_equal((z['y_completed_stage'].sum(2)*terminal).sum(1)+drain,
                                   increments), (path, 'last CPU completion and settlement'))
        workers, kernel, hardware = z['s_workers'], z['s_kernel'], z['s_hardware']
        supply, low, events = z['y_supply'], z['y_throttled_s'], z['y_rate_changes']
        contract = z['s_contract']
        expected = np.stack([contract_for(row['seed'],t,row['mode']) for t in z['s_t']])
        require(contract.shape == (12,32) and np.array_equal(contract,expected)
                and np.array_equal(contract,z['y_contract']), (path,'tenancy class'))
        residual = verify_supply(workers, supply, low, events, contract, path, rates=z['s_nodes'][:,:,0])
        row.update(contract_active=int((contract > 0).sum()),max_supply_error=residual, throttled_s=float(low.sum()),
                   rate_changes=int(events.sum()), supply=float(supply.sum()))
        for item, width in ((workers, 32), (kernel, 22), (hardware, 32)):
            require(item.shape == (12, width) and np.all(item == item[0]), path)
            signature.update(item[0].tobytes())
        require(np.all(workers > 0) and np.all((kernel >= 0) & (kernel < table.shape[0]))
                and np.all((hardware >= 0) & (hardware < table.shape[1])), path)
        factor = table[kernel[0, :, None], hardware[0, None, :]]
        require(np.array_equal(factor, z['s_factor'][0]), (path, 'factor mismatch'))
        ordinary, served, queue = z['y_boundary_dwell'], z['y_served'], z['y_queue']
        # A request may use the entire node. The worker count is already
        # included in the aggregate CPU rate, so no worker multiplier belongs here.
        service = served
        residence = np.concatenate((ordinary[:, :704].reshape(-1, 22, 32),
                                    ordinary[:, 704:2992].reshape(-1, 22, 104)), 2)
        require(served.sum(1).max() <= 7200.+1.e-4 and np.min(served) >= -1.e-5
                and np.min(queue) >= -1.e-5 and close(service+queue, residence),
                (path, 'full-rate service + sharing excess'))
        signals = z['y_interference']
        require(signals.shape == (12, 136, 22, 2)
                and np.array_equal(signals[..., 0], queue.transpose(0, 2, 1))
                and np.array_equal(signals[..., 1], residence.transpose(0, 2, 1)),
                (path, 'physical channel ordering'))
        cost, area = z['y_cost'], z['y_area']
        require(close(cost, ordinary.sum(1)+z['y_tail'])
                and close(z['y_delay']+z['y_age'], area)
                and close(cost.reshape(4, 3), np.diff(area.reshape(4, 3), axis=1,
                          prepend=np.full((4, 1), start['area']))), (path, 'area'))
        require(np.array_equal(z['y_windows'].sum((1, 2, 3)).reshape(4, 3),
                               np.diff(z['y_arrived'].reshape(4, 3), axis=1,
                                       prepend=np.full((4, 1), start['arrived']))), (path, 'arrivals'))
        visits = z['y_od'].sum(2)
        require(np.all(visits >= 0) and not np.any(visits[x == 0]), (path, 'dispatch'))
        channels = np.concatenate((visits.reshape(12, -1), ordinary[:, 704:2992],
                                   served.sum(1), queue.sum(1), ordinary[:, 2992:]), axis=1)
        require(np.array_equal(z['y_feedback'], channels), (path, 'recorded physical feedback'))
        # The deployment stage work multiplier is common to all hosts.
        # With fixed stage counts, assignment cannot change its placement average.
        k = x.sum(2)
        row.update(cpu_wait_s=float(queue[:, :, :32].sum()), wire_wait_s=float(queue[:, :, 32:].sum()),
                   cpu_service_s=float(service[:, :, :32].sum()), wire_service_s=float(service[:, :, 32:].sum()),
                   ordinary_access_s=float(ordinary[:, 2992:].sum()), placements=int(k.sum()),
                   selected_factor=float((x*factor).sum()), uniform_factor=float((k*factor.mean(1)).sum()),
                   assigned_factor=float((visits*factor).sum()), assignments=int(visits.sum()),
                   cpu_util_peak=float(served[:, :, :32].sum(1).max()/7200.),
                   wire_util_peak=float(served[:, :, 32:].sum(1).max()/7200.))
        return continuation


def block(rows):
    result = window(rows)
    n = sum(r['arrivals'] for r in rows)
    def total(key):
        return math.fsum(r[key] for r in rows)
    parts = {k[:-2]: total(k)*1000/n for k in PARTS}
    # A second partition. Tail is not added again to CPU, wire or access above.
    detail = {k[:-2]: total(k)*1000/n for k in ('cpu_wait_s', 'cpu_service_s', 'wire_wait_s',
              'wire_service_s', 'ordinary_access_s', 'tail_s', 'inherited_age_s')}
    require(close(sum(parts.values()), result['ms']) and close(sum(detail.values()), result['ms']),
            ('block balance', result['first'], result['last']))
    require(close(total('selected_factor'), total('uniform_factor')), 'host-dependent work factor')
    return dict(**result, requests=n, reward_s=-total('total_delay_s')/n,
                parts_ms=parts, queue_service_ms=detail, boundaries=12*len(rows),
                severe_rate=result['severe']/(12*len(rows)),
                variable_contract_fraction=total('contract_active')/(12*32*len(rows)),
                max_supply_integral_error=max(r['max_supply_error'] for r in rows),
                supply=total('supply'), rate_changes=int(total('rate_changes')),
                throttled_fraction=total('throttled_s')/(12*32*len(rows)*PERIOD),
                cpu_util_peak=max(r['cpu_util_peak'] for r in rows),
                wire_util_peak=max(r['wire_util_peak'] for r in rows),
                selected_factor=total('selected_factor')/total('placements'),
                matched_uniform_factor=total('uniform_factor')/total('placements'),
                assigned_factor=total('assigned_factor')/total('assignments'))


def registered(source, cfg):
    require(source in {'G1', 'T1', 'G2', 'T2'} and cfg['updates'] == 1536
            and cfg['variant'] == ('graph' if source[0] == 'G' else 'pair')
            and cfg['seed'] == 187000+int(source[1]), (source, 'unexpected preregistered run'))


def training(source, limit, block_size, verify, registry):
    folder = ROOT/source
    meta = read(folder/'run.json')
    cfg = meta['config']
    if not verify:
        registered(source, cfg)
    sid, planned, mode = cfg['seed'], cfg['updates'], run_mode(meta)
    if limit is None:
        limit = planned
    require(cfg['command'] == ('verify187' if verify else 'train187') and cfg['run'] == source
            and cfg['workers'] > 0 and meta['rng_experiment'] == 187
            and cfg['mode'] == mode and cfg['variant'] in VARIANTS and meta['init'] == 'random'
            and meta['initial_seed'] == draw_seed(sid, 0, 2)
            and meta['scenes'] == [draw_seed(sid, j, 0) for j in range((planned+3)//4)]
            and 0 < limit <= planned and (folder/'step_0000.pt').is_file(), source)
    table = catalog(meta)
    require(meta['initial_sha256'] == sha(folder/'step_0000.pt'), (source, 'initial checkpoint'))
    with (folder/'updates.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(line) for line in islice(f, limit)]
        if limit == planned:
            require(len(rows) == planned and not f.read().strip(), (source, 'incomplete or extra updates'))
            done = read(folder/'complete.json')
            require(done['steps'] == limit and done['deployments'] == 12*limit
                    and done['checkpoint_sha256'] == rows[-1]['checkpoint_sha256'], source)
    require(len(rows) == limit, f'{source}: found {len(rows)} of {limit} updates')
    signature, factors, carry = hashlib.sha256(), {}, None
    for i, r in enumerate(rows, 1):
        require(r['step'] == i and r['length'] == 12 and r['periods'] == 3 and r['deployments'] == 12*i
                and r['mode'] == mode and r['seed'] == meta['scenes'][(i-1)//4] and r['temperature'] == 1.
                and r['block']['carrier'] == (draw_seed(sid, i, 1) % 4 if i % 4 else None)
                and r['check']['extra'] == int(i % 4 != 0) and 0 <= r['replay'] <= 1.e-7
                and r['trace'] == f'episode_{i:04d}.npz' and r['checkpoint'] == f'step_{i:04d}.pt'
                and (folder/r['checkpoint']).is_file() and r['completed'] == r['arrivals'] > 0
                and r['mean_s'] == -r['reward'] and math.isclose(r['mean_s'], r['total_delay_s']/r['arrivals'])
                and all(math.isfinite(t) for t in (*r['learning_rates'], *r['raw_norm'], r['adv_rms'],
                                                   r['displacement'], r['entropy'])), (source, i))
        path = folder/r['trace']
        require(sha(path) == r['trace_sha256']
                and sha(folder/r['checkpoint']) == r['checkpoint_sha256'], (source, i, 'file hashes'))
        # Checks cover binary action sequences, STOP, RAM, SSD, stage
        # coverage, scored settlement, warm carry and matched request fingerprints.
        carry = physical_trace(path, r, table, signature, factors, carry)
    fingerprint = signature.hexdigest()
    require(registry.setdefault((sid, limit), fingerprint) == fingerprint, (source, 'unmatched inputs'))
    return dict(run=source, verify=verify, mode=mode, seed=sid, variant=cfg['variant'], version=meta['version'],
                init=meta['init'], planned=planned, updates=limit, input_sha256=fingerprint,
                initial_sha256=meta['initial_sha256'], manifest_sha256=meta['manifest_sha256'],
                table_sha256=meta['table_sha256'], config=cfg, parameters=meta['parameters'],
                queue_definition=meta['queue_definition'], served_definition=meta['served_definition'],
                weights=sha(folder/rows[-1]['checkpoint']), dll_sha256=meta['dll_sha256'],
                count=12*limit, extra=sum(r['check']['extra'] for r in rows), seconds=rows[-1]['elapsed'],
                max_replay=max(r['replay'] for r in rows),
                max_absolute_area_error=max(r['check']['conservation_max'] for r in rows),
                total=block(rows), blocks=[block(rows[i:i+block_size]) for i in range(0, limit, block_size)],
                curves=dict(step=[r['step'] for r in rows], requests=[r['arrivals'] for r in rows],
                            raw_s=[r['reward'] for r in rows], raw_ms=[1000*r['mean_s'] for r in rows],
                            severe=[r['pending_10k'] for r in rows], peak=[r['pending_peak'] for r in rows],
                            branch_ms=[[1000*v for v in r['individual']] for r in rows]))


def flow(folder, f, periods, registry, table, mode, fixed=False):
    sid = f['seed']
    require(f['mode'] == mode and f['periods'] == periods and f['path'] == f'm{mode}_s{sid}.jsonl', folder)
    path = folder/f['path']
    require(sha(path) == f['sha256'], path)
    rows = [json.loads(x) for x in path.read_text('utf8').splitlines()]
    require(len(rows) == periods and rows[-1]['remaining'] == 0
            and rows[-1]['arrived'] == rows[-1]['completed'] == f['n'] == f['count'] == f['completed'] > 0,
            path)
    signature, residence = hashlib.sha256(), 0.
    supply = np.array([r['supply'] for r in rows])
    low = np.array([r['throttled_s'] for r in rows])
    changes = np.array([r['rate_changes'] for r in rows])
    contract = np.array([r['contract'] for r in rows])
    require(np.array_equal(contract, np.stack([contract_for(sid,t,mode) for t in range(periods)])),
            (path,'tenancy class'))
    budget = verify_supply(np.array([r['workers'] for r in rows]), supply, low, changes, contract, path,
                           total_rate=np.array([r['cpu_capacity'] for r in rows]))
    schedule = hashlib.sha256(np.stack((supply,low,changes,contract)).astype('<f8').tobytes()).hexdigest()
    require(registry.setdefault(('schedule',sid,periods), schedule) == schedule, (path, 'supply drift'))
    factor = table[np.array(rows[0]['stage_kernel'])[:, None], np.array(rows[0]['host_model'])[None, :]]
    require(factor.shape == (22, 32) and hashlib.sha256(factor.tobytes()).hexdigest() == f['factor'], path)
    replicas, expected = 0, 0.
    choices = rows[:4] if fixed else rows
    for j, r in enumerate(rows):
        require(r['index'] == j and r['seed'] == sid and r['mode'] == mode
                and r['reused'] == (fixed and j >= 4)
                and r['done'] == (j == periods-1) and r['draw'] == draw_seed(sid, j, 3)
                and r['factor'] == f['factor'] and r['network'] == f['network']
                and all(r[k] == rows[0][k] for k in ('workers', 'stage_kernel', 'host_model')), (path, j))
        if r['reused']:
            require(r['x_hex'] == rows[3]['x_hex']
                    and not {'logz', 'conditional_logp', 'forced', 'replay'}.intersection(r), (path, j, 'reuse'))
        else:
            require(r['logz'] == 0 and math.isfinite(r['conditional_logp'])
                    and 0 <= r['replay'] <= 1.e-7, (path, j, 'policy'))
        signature.update((' '.join(str(r[k]) for k in ('seed', 'mode', 'index', 'draw', 'fingerprint',
                                                       'arrived', 'frame', 'network', 'factor'))+'\n').encode())
        x = np.unpackbits(np.frombuffer(bytes.fromhex(r['x_hex']), np.uint8)).reshape(22, 32)
        require(np.all(x.sum(1) > 0) and x.sum(1).tolist() == r['copies']
                and x.sum(0).tolist() == r['node_copies']
                and math.isclose(float((x*factor).sum()), r['selected_factor_sum']), (path, j))
        replicas += int(x.sum())
        expected += float(x.sum(1) @ factor.mean(1))
        residence += r['request_s']
        require(r['arrived'] - r['completed'] == r['remaining'] >= 0
                and (r['done'] or r['tail_s'] == 0.)
                and (not r['done'] or r['outstanding_age_s'] == 0.)
                and (r['done'] or r['pending'] == r['remaining'])
                and close(sum(r['parts']), r['request_s'])
                and close(residence, r['outstanding_age_s'] + r['cumulative_delay_s'])
                and close(sum(r['stage_cpu_s']), r['parts'][0])
                and close(sum(r['stage_wire_s']), r['parts'][1])
                and close(sum(r['node_cpu_s']), r['parts'][0])
                and -.001 <= r['cpu_wait_s'] <= r['parts'][0]+.001
                and -.001 <= r['wire_wait_s'] <= r['parts'][1]+.001, (path, j))
    require(signature.hexdigest() == f['inputs'] == registry.setdefault((sid, periods), f['inputs']), path)
    require(close(residence, f['request_s']) and math.isclose(residence/f['n'], f['mean_s'], rel_tol=3.e-8)
            and close(np.sum([r['parts'] for r in rows], axis=0), f['parts'])
            and close(sum(r['tail_s'] for r in rows), f['tail_s'])
            and max(r['pending'] for r in rows) == f['peak']
            and sum(r['pending'] > 10000 for r in rows) == f['severe']
            and sum(r['forced'] for r in choices) == f['forced']
            and max(r['replay'] for r in choices) == f['replay'] and f['decisions'] == len(choices)
            and f['forced']+f['active'] == len(choices) and math.isclose(replicas/periods, f['mean_k']), path)
    return dict(seed=sid, n=f['n'], mean_ms=1000*residence/f['n'], inputs=f['inputs'],
                variable_contract_fraction=float((contract>0).mean()),
                supply=float(supply.sum()), rate_changes=int(changes.sum()), supply_sha256=schedule,
                throttled_fraction=float(low.mean()/PERIOD), max_supply_integral_error=budget,
                first_four_sha256=hashlib.sha256(b''.join(bytes.fromhex(r['x_hex']) for r in rows[:4])).hexdigest(),
                selected_factor=math.fsum(r['selected_factor_sum'] for r in rows)/replicas,
                matched_uniform_factor=expected/replicas, peak=f['peak'], severe=f['severe'],
                cpu_wait_s=math.fsum(r['cpu_wait_s'] for r in rows),
                wire_wait_s=math.fsum(r['wire_wait_s'] for r in rows),
                peak_by_period=[r['pending'] for r in rows])


def panel(folder, result, step, tag, registry):
    report = read(folder/'summary.json')
    mode = run_mode(report)
    require(mode == result['mode'], (folder,'training and evaluation modes differ'))
    cfg, flows, a = report['config'], report['flows'], report['aggregate'][str(mode)]
    seeds, periods, source = cfg['seeds'], cfg['periods'], result['run']
    if not result['verify']:
        require(seeds == SEEDS['dev' if tag == 'dev' else 'main']
                and periods == (12 if tag == 'dev' else 168), folder)
    require(report['complete'] and cfg['command'] == 'evaluate187' and cfg['run'] == folder.name
            and cfg['source'] == source and cfg['step'] == step and cfg['fixed'] == (tag == 'fixed')
            and cfg['modes'] == [mode] and cfg['ablate'] == ('none' if tag in SEEDS or tag == 'fixed' else tag)
            and report['temperature'] == 1. and cfg['temp'] in (None, 1.)
            and report['variant'] == result['variant'] and report['dll_sha256'] == result['dll_sha256']
            and report['training_version'] == result['version']
            and report['manifest_sha256'] == result['manifest_sha256']
            and report['table_sha256'] == result['table_sha256']
            and report['weight'] == sha(ROOT/source/f'step_{step:04d}.pt')
            and [f['seed'] for f in flows] == seeds, folder)
    snapshot = [json.loads(v) for v in (folder/'flows.jsonl').read_text('utf8').splitlines()]
    require(sorted(snapshot, key=lambda v: v['seed']) == flows, folder)
    table = catalog(report)
    by_flow = [flow(folder, f, periods, registry, table, mode, cfg['fixed']) for f in flows]
    n = sum(f['n'] for f in flows)
    total = math.fsum(f['request_s'] for f in flows)
    require(n == a['count'] == a['n'] and math.isclose(total, a['request_s'])
            and math.isclose(total/n, a['mean_s'])
            and close(1000*np.sum([f['parts'] for f in flows], axis=0)/n, a['parts_ms'])
            and max(f['replay'] for f in flows) == a['replay'] and max(f['peak'] for f in flows) == a['peak']
            and all(sum(f[k] for f in flows) == a[k] for k in ('severe', 'decisions', 'forced', 'active')),
            folder)
    return dict(**a, step=step, name=folder.name, periods=periods, individual=by_flow,
                cpu_wait_ms=1000*sum(f['cpu_wait_s'] for f in by_flow)/n,
                wire_wait_ms=1000*sum(f['wire_wait_s'] for f in by_flow)/n,
                weight=report['weight'], fixed=cfg['fixed'], boundaries=periods*len(flows),
                severe_rate=a['severe']/(periods*len(flows)))


def evaluations(result, args, registry):
    source, limit = result['run'], result['updates']
    for tag in SEEDS:
        steps = getattr(args, tag+'_steps')
        if steps is not None:
            require(all(0 <= k <= limit for k in steps), f'{source}: requested step outside audit prefix')
        if steps is None:
            steps = [int(d.name[-4:]) for d in ROOT.glob(f'{tag}_{source}_????')
                     if d.is_dir() and d.name[-4:].isdigit()]
        steps = sorted(set(i for i in steps if 0 <= i <= limit))
        if tag == 'main' and limit == result['planned']:
            require(limit in steps, f'{source}: missing final 168-period evaluation')
        result[tag] = [panel(ROOT/f'{tag}_{source}_{k:04d}', result, k, tag, registry) for k in steps]
        require(len({p['periods'] for p in result[tag]}) <= 1, f'{source}: mixed {tag} horizons')
    require(result['dev'] or result['main'], f'{source}: no evaluation, use --training-only')
    if args.ablations and result['variant'] == 'graph':
        require(limit == result['planned'], 'Ablations require the final checkpoint')
        result['ablations'] = {}
        for tag in ('uniform', 'graph', 'history', 'prefix', 'fixed'):
            k = 0 if tag == 'uniform' else limit
            result['ablations'][tag] = panel(ROOT/f'{tag}_{source}_{k:04d}', result, k, tag, registry)
        fixed = result['ablations']['fixed']
        require([v['first_four_sha256'] for v in fixed['individual']] ==
                [v['first_four_sha256'] for v in result['main'][-1]['individual']],
                f'{source}: fixed comparison must begin with identical choices')


def comparisons(runs):
    pairs = []
    for r in runs.values():
        if r['variant'] != 'graph' or 'main' not in r:
            continue
        for tag in SEEDS:
            for p in r[tag]:
                refs = [q for t in runs.values() if t['seed'] == r['seed'] and t['variant'] != 'graph'
                        for q in t[tag] if q['step'] == p['step']]
                if tag == 'main' and p['step'] == r['planned']:
                    refs += list(r.get('ablations', {}).values())
                for ref in refs:
                    require(p['n'] == ref['n'] and [v['inputs'] for v in p['individual']]
                            == [v['inputs'] for v in ref['individual']], (p['name'], ref['name']))
                    pairs.append(dict(graph=p['name'], reference=ref['name'],
                                      graph_minus_reference_ms=1000*(p['mean_s']-ref['mean_s']),
                                      by_flow_ms=[x['mean_ms']-y['mean_ms'] for x,y in
                                                  zip(p['individual'], ref['individual'])],
                                      severe_boundaries=[p['severe'], ref['severe']]))
    return pairs


INK, SUBTLE, GRID = '#102F4A', '#425E73', '#DDE7EB'
TEAL, RUST, PALE = '#006E6E', '#A94710', '#91AFC4'
WIDTH, LEFT, RIGHT = 2320, 190, 2210


def extent(x):
    """Round up on a linear axis, retaining the most extreme observation."""
    unit = 10.**(math.floor(math.log10(max(x, .001)))-1)
    return max(1, math.ceil(x/unit))*unit


def figure(result, evaluating=False):
    n, c, blocks = result['updates'], result['curves'], result['blocks']
    tags = [tag for tag in SEEDS if result.get(tag)]
    height = 291+sum(580+184*math.ceil(len(result[tag])/10) for tag in tags) if evaluating else 1788
    canvas = Image.new('RGB', (WIDTH*SCALE, height*SCALE), 'white')
    draw = ImageDraw.Draw(canvas)

    def pt(x, y):
        return round(x*SCALE), round(y*SCALE)

    def label(x, y, s, size=24, color=INK, bold=False, anchor='lm', limit=None):
        s = str(s)
        while limit and font(size, bold).getlength(s) > limit*SCALE and size > 12:
            size -= 1
        draw.text(pt(x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    def line(x, y, u, v, color, width=1):
        draw.line((pt(x, y), pt(u, v)), fill=color, width=max(1, round(width*SCALE)))

    def mark(x, y, color, radius):
        draw.ellipse((pt(x-radius, y-radius), pt(x+radius, y+radius)), fill=color)

    def X(k):
        return LEFT+(RIGHT-LEFT)*k/n

    def axes(y, title, subtitle, h, scale, negative=False, fraction=False):
        label(75, y, title, 33, INK, True)
        label(RIGHT, y, subtitle, 24, SUBTLE, anchor='rm', limit=1470)
        top = y+52
        bottom = top+h
        def Y(v):
            return top-h*v/scale if negative else bottom-h*v/scale
        for k in sorted({round(n*j/8) for j in range(9)}):
            line(X(k), top, X(k), bottom, GRID)
            label(X(k), bottom+29, k, 22, INK, anchor='mm')
        label(LEFT-15, bottom+29, '更新次数', 22, SUBTLE, anchor='rm')
        for j in range(6):
            v = scale*j/5*(-1 if negative else 1)
            text = ('0' if j == 0 else f'{v:.0%}' if fraction else
                    f'{v:,.3f}' if scale < 10 else f'{v:,.1f}')
            label(LEFT-16, Y(v), text.replace('-', '−'), 22, SUBTLE, anchor='rm', limit=155)
            line(LEFT, Y(v), RIGHT, Y(v), GRID if j else '#7B93A5', 1.2)
        return Y

    def path(points, color, width):
        if len(points) > 1:
            draw.line([pt(x, y) for x, y in points], fill=color, width=round(width*SCALE), joint='curve')

    def block_lines(Y, key, color, cap=None):
        for b in blocks:
            if cap is not None and b[key] > cap:
                continue
            x0 = X(max(0, b['first']-.48))
            x1 = X(min(n, b['last']+.48))
            line(x0, Y(b[key]), x1, Y(b[key]), color, 4.5)

    stage = '工程核验' if result['verify'] else '从零训练'
    label(78, 46, f'Agent-D   /   REBUILD187   /   异步模式 {result["mode"]}      ·      {result["run"]}     {VARIANTS[result["variant"]]}',
          28, TEAL, True, limit=1290)
    label(RIGHT, 46, f'{stage}    /    种子 {result["seed"]}    /    温度 1', 25, SUBTLE, anchor='rm')
    label(76, 116, '共同外部场景的全请求时延' if evaluating else '部署策略的训练表现', 48, INK, True)
    label(RIGHT, 116, f'{n:,} 次更新    ·    {result["count"]:,} 张计分部署    ·    {result["extra"]:,} 次额外承接',
          29, INK, True, 'rm')
    line(78, 175, RIGHT, 175, GRID, 2)
    if not evaluating:
        label(78, 213, '每批 4 条轨迹，每条 3 次部署。采样后更新一次。所有刻度均为线性。训练成本含每条轨迹起始积压的已有等待和末次自然结清。', 25, SUBTLE)
        Y = axes(288, '01    完整 Reward（秒）',
                 f'浅色为逐批原值，深色横线为每 {result["block_size"]} 批的请求加权值。Reward = −全请求平均时延，越接近 0 越好。',
                 387, extent(-min(c['raw_s'])), negative=True)
        points = [(X(k), Y(v)) for k, v in zip(c['step'], c['raw_s'])]
        path(points, PALE, 1.5)
        for u, v in points:
            mark(u, v, PALE, min(4, 950/n))
        block_lines(Y, 'reward_s', TEAL)
        # A scale derived only from the recorded run. It affects the detail
        # panel alone. Reward, block means and severe counts are untouched.
        cap = extent(float(np.quantile(c['raw_ms'], .95)))
        high = sum(v > cap for v in c['raw_ms'])
        Y = axes(870, '02    时延细节（毫秒）',
                 f'按本次逐批均值的第 95 百分位向上取整定标。三角标出超出 {cap:,.1f} 毫秒的 {high:,} 批，图 01 保留全部原值。',
                 262, cap)
        segment = []
        for k, d in zip(c['step'], c['raw_ms']):
            if d <= cap:
                segment.append((X(k), Y(d)))
                mark(X(k), Y(d), PALE, min(4, 950/n))
            else:
                path(segment, PALE, 1.6)
                segment = []
                w = min(6, 970/n)
                draw.polygon((pt(X(k), Y(cap)-11), pt(X(k)-w, Y(cap)-2),
                              pt(X(k)+w, Y(cap)-2)), fill=RUST)
        path(segment, PALE, 1.6)
        block_lines(Y, 'ms', TEAL, cap)
        t = result['total']
        Y = axes(1314, '03    严重积压边界占比',
                 f'每批 12 个计分边界，未完成请求数 > 10,000 记一次。共 {t["severe"]:,} / {t["boundaries"]:,} 次，峰值 {t["peak"]:,} 个请求。',
                 189, 1., fraction=True)
        for k, severe in zip(c['step'], c['severe']):
            if severe:
                line(X(k), Y(0), X(k), Y(severe/12), RUST, min(14., (RIGHT-LEFT)*.82/n))
        if t["severe"] == 0:
            label((LEFT+RIGHT)/2, Y(.5), '全部计分边界均未出现超过一万条未完成请求', 24,
                  SUBTLE, anchor='mm')
        last = blocks[-1]
        footer = (f'全部计分请求加权均值   {t["ms"]:,.3f} ms      ·      '
                  f'末块第 {last["first"]}–{last["last"]} 批   {last["ms"]:,.3f} ms      ·      '
                  '末块按实际批数统计，不补样，不截除失稳。')
    else:
        y = 242
        for tag in tags:
            pts = result[tag]
            title = '开发流' if tag == 'dev' else '独立长流'
            ymax = extent(max(a['mean_ms'] for p in pts for a in p['individual']))
            Y = axes(y, title+'时延（毫秒）',
                     f'每条流 {pts[0]["periods"]} 个连续周期。橙点为单流，深色为共同场景按请求数加权的均值。横轴为真实更新次数。',
                     336, ymax)
            point_list = []
            for panel_result in pts:
                x = X(panel_result['step'])
                for f in panel_result['individual']:
                    mark(x, Y(f['mean_ms']), RUST, 5.5)
                point_list.append((x, Y(1000*panel_result['mean_s'])))
            path(point_list, TEAL, 3.5)
            for x, value in point_list:
                mark(x, value, TEAL, 6)
            y += 481
            for start in range(0, len(pts), 10):
                chunk = pts[start:start+10]
                width = (RIGHT-300)/len(chunk)
                for i, text in enumerate(('更新次数', '均值（毫秒）', '过万边界数', '积压峰值')):
                    label(78, y+40*i, text, 22, SUBTLE)
                    for j, v in enumerate(chunk):
                        value = [v['step'], f'{v["mean_s"]*1000:,.3f}', v['severe'], f'{v["peak"]:,}'][i]
                        label(300+(j+.5)*width, y+40*i, value, 23, TEAL if i == 1 else INK,
                              i == 1, 'mm', width-8)
                y += 184
            y += 99
        footer = '各图采用独立线性量程，仅连接实际评估点。过万边界指周期末未完成请求数 > 10,000。末次自然结清，不删除失败流。'
    line(78, height-78, RIGHT, height-78, GRID, 2)
    label(78, height-39, footer, 24, SUBTLE, limit=RIGHT-78)
    return canvas.resize((WIDTH, height), Image.Resampling.LANCZOS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', nargs='+', required=True)
    p.add_argument('--limit', type=int, help='Complete prefix of updates. Defaults to each run.json horizon.')
    p.add_argument('--block-size', type=int, default=32, help='Disjoint request-weighted blocks')
    p.add_argument('--training-only', action='store_true')
    p.add_argument('--verify', action='store_true', help='Only accept engineering verification runs')
    p.add_argument('--dev-steps', type=int, nargs='+')
    p.add_argument('--main-steps', type=int, nargs='+')
    p.add_argument('--ablations', action='store_true')
    args = p.parse_args()
    if (len(set(args.sources)) != len(args.sources) or
            any(not s or (ROOT/s).resolve().parent != ROOT.resolve() or Path(s).name != s
                for s in args.sources)):
        p.error('Specify distinct local training folders')
    if args.block_size <= 0 or (args.limit is not None and args.limit <= 0):
        p.error('Provide positive block size and update count')
    if args.training_only and (args.ablations or args.dev_steps or args.main_steps):
        p.error('Do not mix --training-only and evaluation options')
    if any(k < 0 for lst in (args.dev_steps, args.main_steps) if lst for k in lst):
        p.error('Negative evaluation step')
    runs, inputs, scenarios, paired = {}, {}, {}, {}
    for source in args.sources:
        r = runs[source] = training(source, args.limit, args.block_size, args.verify, paired)
        r['block_size'] = args.block_size
        ids = read(ROOT/source/'run.json')['scenes']
        require(scenarios.setdefault(r['seed'], ids) == ids, f'{source}: different training streams')
        print(source, 'updates', r['updates'], 'requests', r['total']['requests'],
              'mean ms', r['total']['ms'], 'severe', r['total']['severe'],
              'replay max', r['max_replay'], flush=True)
        if not args.training_only:
            evaluations(r, args, inputs)
            for tag in SEEDS:
                print(source, tag, [(v['step'], round(v['mean_s']*1000, 4), v['severe']) for v in r[tag]])
    for key in ('mode', 'dll_sha256', 'manifest_sha256', 'table_sha256', 'queue_definition', 'served_definition'):
        require(len({r[key] for r in runs.values()}) == 1, f'Physical definition mismatch: {key}')
    scenes = sum(scenarios.values(), []) + SEEDS['dev'] + SEEDS['main']
    require(len(scenes) == len(set(scenes)), 'Duplicate or overlapping train/dev/test scenarios')
    if not args.training_only:
        for tag in SEEDS:
            plans = {s: [(v['step'], v['periods']) for v in r[tag]] for s, r in runs.items()}
            if len({tuple(v) for v in plans.values()}) > 1:
                print('Different evaluation schedules. Only compare shared checkpoints.', plans)
    notes = dict(
        setting='Asynchronous requests, heterogeneous CPU service contracts and a single compiler profile.',
        mode=next(iter(runs.values()))['mode'],
        supply='Ordinary 7200 s capacity integral per node. Change counts and low-rate time exclude drain.',
        checks='Training actions, recorded probability replay errors and physical ledgers. No new rollouts.',
        blocks='Non-overlapping, weighted by all scored requests, including the final partial block.',
        composition='parts_ms and queue_service_ms are alternate partitions of the same cost. Do not add.',
        queue='cpu_wait and wire_wait are compatibility names for excess residence under continuous '
              'sharing, relative to exclusive use of the whole node or link. These terms exclude '
              'natural settlement. Access is aggregate uplink residence.',
        endpoint='Completion at the last CPU stage. No return route or downlink.',
        feedback='Checked both channels and their accounting. This does not prove the actor uses them.',
        verification='SHA-256 of every training trace and checkpoint, simulator, catalog and manifest.',
        factor='Host independent. Selected and matched-uniform work factors must agree at fixed counts.',
        quantiles='Pooled quantiles are read from the original evaluator, not recomputed from means.',
        evaluations='Only discovered or explicitly requested checkpoints. Check the returned lists against the protocol.')
    phase = 'train' if args.training_only else 'full'
    if args.verify:
        phase = 'verify_'+phase
    if args.ablations:
        phase += '_ablations'
    limits = sorted(set(r['updates'] for r in runs.values()))
    suffix = '-'.join(f'{k:04d}' for k in limits)+'_'+'_'.join(args.sources)
    extra = f'_b{args.block_size}' if args.block_size != 32 else ''
    out = ROOT/f'audit_{phase}_{suffix}{extra}.json'
    payload = json.dumps(dict(**runs, paired=comparisons(runs), notes=notes),
                         allow_nan=False, indent=2)
    for source, r in runs.items():
        for evaluated in ([False] if args.training_only else [False, True]):
            name = 'latency' if evaluated else 'reward'
            target = ROOT/f'{name}_{source}_{r["updates"]:04d}{extra}.png'
            with figure(r, evaluated) as image:
                image.save(target, dpi=(180, 180))
            print(target, flush=True)
    out.write_text(payload, encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()
