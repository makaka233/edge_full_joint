"""V5 training tape reader and action-only feature extraction, before any V6 outcomes."""
from hashlib import sha256
import json

import numpy as np
import torch

from .environment_b_build import routes
from .environment_b_design import fees, legal
from .environment_b_pair import require
from .urban_graph_history import _sealed
from .urban_position_paths import chain_times
from .urban_v3_audit import verify_files
from .urban_v3_report import _rows
from .urban_v5 import ROOT as V5, TRAIN
from .urban_v5_training import _read

ARCHIVE = V5/'run'
STAMP = '5228787697deec7102de4ecabf86b2f33b713e7fb0f1566b881d29887cb40b29'


def read(path):
    return json.loads(path.read_bytes())


def layout(h, hw):
    raw = bytes.fromhex(h)
    require(len(raw) == 112, 'Invalid layout length')
    x = np.unpackbits(np.frombuffer(raw, 'u1')).reshape(28, 32).astype(bool)
    require(legal(x, hw), 'Infeasible archived deployment')
    return x


def label(row, parts, x, hw):
    require([int(r['service_id']) for r in parts] == list(range(10))
            and all(r['arm'] == row['arm'] and r['demand'] == row['demand'] for r in parts)
            and all(sum(int(r[k]) for r in parts) == int(row[k])
                    for k in ('arrived', 'completed', 'timeouts')), 'Service cohort mismatch')
    y = np.array([.01 * int(r['arrived']) * float(r['penalized_ms'] or 0)
                  / int(row['arrived']) for r in parts])
    h, _ = fees(x, x, hw)
    require(abs(h-float(row['holding'])) < 1e-9 and float(row['switch']) == 0
            and abs(.01*float(row['penalized_ms'])-y.sum()) < 1e-7
            and abs(h+y.sum()+float(row['reward'])) < 1e-7, 'Unreconciled reward')
    return y


def archive(hw):
    receipt = json.loads(_sealed(ARCHIVE/'receipt.json', STAMP))
    verify_files(ARCHIVE, receipt['hashes'], False)
    rows, _ = _read(ARCHIVE)
    scheduler = read(ARCHIVE/'identity.json')['physics']['scheduler']['s24']
    actions, labels, slots, records = [], [], [], []
    seen, tapes = set(), set()
    for day, slot, key in (case for batch in TRAIN for case in batch):
        folder = ARCHIVE/str(key)
        plans, check = read(folder/'plans.json'), read(folder/'verified.json')
        stamp = check['request_sha256']
        require(check['status'] == 'PASS' and read(folder/'input.json')['abi_sha256'] == stamp
                and stamp not in tapes and read(folder/'group.json')['scheduler_sha256'] == scheduler,
                'Training input mismatch')
        tapes.add(stamp)
        parts = _rows(folder/'services.csv')
        group = [r for r in rows if int(r['demand']) == key]
        require(len(group) == 8 and set(plans) == {r['arm'] for r in group} and len(parts) == 80,
                'Missing archived arm')
        for r in group:
            name = r['arm']
            encoded, = plans[name]
            x = layout(encoded, hw)
            ref = check['arms'][name]
            h = sha256(x).hexdigest()
            require(stamp == r['request_sha256'] and (int(r['day']), int(r['slot'])) == (day, slot)
                    and h == ref['layout_sha256'] == r['matrix_sha256'] and h not in seen
                    and abs(float(r['reward'])-ref['reward']) < 1e-7, 'Training identity mismatch')
            y = label(r, [v for v in parts if v['arm'] == name], x, hw)
            seen.add(h)
            slots.append(slot)
            actions.append(x)
            labels.append(y)
            records.append(dict(tape_index=len(tapes)-1, demand=key, slot=slot, arm=name,
                                request_sha256=stamp, matrix_sha256=h, reward=float(r['reward']),
                                holding=float(r['holding']), **{f'y{i}':v for i,v in enumerate(y)}))
    require(len(seen) == 256 and len(tapes) == 32, 'Incomplete training set')
    inputs, _, _ = features(hw, np.stack(actions), slots)
    return inputs.reshape(32, 8, 10, -1), torch.tensor(np.stack(labels).reshape(32, 8, 10)), records


def features(hw, xs, slots):
    """Only hardware, deployments and clock. No measured request statistics."""
    require(xs.dtype == bool and xs.shape == (len(slots), 28, 32)
            and all(s in (0, 3, 6, 9) for s in slots) and xs.any(2).all(), 'Invalid features')
    time = np.array(hw['work_by_host_CU']) / np.array(hw['cpu_CU_s'])
    links = np.array(hw['input_Mbit'])[:, None, None] * routes(hw)[2]
    holding = np.array([fees(x, x, hw)[0] for x in xs])
    # Potential sharing at the fastest deployed hosts. Each stage distributes one unit
    # of affinity in proportion to its available per-host service rate.
    rate = xs / time
    affinity = rate / rate.sum(2, keepdims=True)
    sharing = (affinity * (affinity.sum(1, keepdims=True)-affinity)).sum(2)
    fastest = np.where(xs, time, np.inf).min(2)
    joint, features_by_service = [], []
    for sid, chain in enumerate(hw['services']):
        path = chain_times(xs, chain, time, links, 'J')
        joint.append(path.mean(1))
        # Isolate the slowest stage on ordinary hardware, independent of the action.
        k = chain[int(time[chain].mean(1).argmax())]
        cols = [path.mean(1), path.std(1), path.max(1), fastest[:, chain].sum(1),
                fastest[:, k], fastest[:, k]/time[k].min(), xs[:, k].sum(1),
                xs[:, chain].sum((1, 2)), rate[:, k].sum(1), rate[:, chain].sum(2).min(1),
                (rate[:, k].sum(1)-1/fastest[:, k]), sharing[:, k], sharing[:, chain].mean(1)]
        onehot = np.broadcast_to(np.eye(10)[sid], (len(xs), 10))
        clock = np.eye(4)[np.asarray(slots)//3]
        features_by_service.append(np.column_stack([*cols, onehot, clock]))
    isolated = -10*np.mean(joint, axis=0)-holding
    return torch.tensor(np.stack(features_by_service, axis=1)), torch.tensor(holding), isolated
