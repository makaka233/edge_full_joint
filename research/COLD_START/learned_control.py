"""Compare trained and zero-update cold S on the very same final deployment decisions."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from research.D_LEARNED.evaluate import restored
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import fixed_decisions, read, run_episode
from research.S_LATENCY.replay import PAIRED_FIELDS
from research.S_LEARNED.paired_report import load_arm
from scripts import exp115_parallel, exp115_train
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare


def compare(seed, cfg):
    demand, index, periods = 20270923, 101, 16
    case = exp115_train.make_case(demand, 'test', index, h=168)
    source = cfg.reference / str(seed) / f'{demand}.test.{index}' / f'joint{cfg.gs}'
    reg = read(source/'registration.json')
    if (reg['case'] != case or reg['periods'] != periods or reg['timing'] != 'joint'
            or reg['base']['seed'] != seed or reg['base']['training_gs'] != cfg.gs
            or reg['deployment']['file']['sha256'] != reg['base']['file']['sha256']):
        raise ValueError('Expected the autonomous original benchmark reference at the specified checkpoint')
    ref_metrics, ref_flows, ref_rows, ref_delays = load_arm(source)
    if len(ref_rows) != periods or ref_flows['request_identity_sha256'] != reg['request_sha256']:
        raise ValueError('Reference flow or horizon differs')
    results = {}
    root = cfg.output / str(seed)
    root.mkdir(parents=True, exist_ok=False)
    for name in ('trained', 'zero'):
        folder = root / name
        native.ROOT = folder/'private'
        native.install('multi')
        snapshots = cfg.study/'snapshots'/str(seed)
        current, final_identity = restored(snapshots/f'{cfg.gs}.pt')
        if (current.hashes() != reg['hashes'] or final_identity['file']['sha256'] != reg['base']['file']['sha256']
                or final_identity['seed'] != seed or final_identity['training_gs'] != cfg.gs):
            raise ValueError('Reference and supplied D/S/T checkpoint differ')
        source_s = final_identity
        final_spec = current.s.specification()
        if name == 'zero':
            cold, source_s = restored(snapshots/'0.pt')
            current.s = cold.s
            if (source_s['seed'] != seed or source_s['training_gs'] != 0 or current.s.updates
                    or current.s.groups_measured or current.s.specification() != final_spec):
                raise ValueError('The cold scheduler must be the same seed before any training')
        elif cfg.gs and (not current.s.updates or not current.s.groups_measured or current.s.online.cold_temperature):
            raise ValueError('Expected a fully learned endpoint S with a greedy frozen decision rule')
        before = current.hashes()
        if not current.s.cold_start or any(v != (source_s['hashes'][k] if k.startswith('S_') else reg['hashes'][k])
                                           for k,v in before.items()):
            raise ValueError('Unexpected S architecture or model swap')
        counts = current.counts()
        with fixed_decisions(ref_rows, current), patch.object(exp115_parallel, 'plan_guard', lambda _: nullcontext()):
            run_episode(folder, current, case, native.read('runs/results/EXP112/protocol.json')['candidate'], periods)
        met, flows, rows, delays = load_arm(folder)
        if (before != current.hashes() or counts != current.counts() or ref_flows != flows
                or any(any(a[k] != b[k] for k in PAIRED_FIELDS) for a,b in zip(ref_rows,rows,strict=True))):
            raise ValueError('Physical flow, registered commands, prices or frozen policy changed')
        if name == 'trained':
            np.testing.assert_array_equal(ref_delays, delays)
            np.testing.assert_array_equal([r['reward_raw'] for r in ref_rows], [r['reward_raw'] for r in rows])
        info = dict(seed=seed, scheduler=name, gs=source_s['training_gs'], updates=current.s.updates,
                    groups=current.s.groups_measured, temperature=current.s.online.cold_temperature,
                    scheduler_specification=current.s.specification(),
                    scheduler_checkpoint_sha=source_s['file']['sha256'], endpoint_checkpoint_sha=final_identity['file']['sha256'],
                    hashes=before, periods=periods, ref_file=str(source), matching_fields=PAIRED_FIELDS,
                    request_sha256=flows['request_identity_sha256'], requests=met['requests'],
                    mean_ms=1000*met['task_penalized'], p99_ms=1000*met['p99'], reward=met['reward'],
                    holding_switching=met['total'], censored=met['censored'], dropped=met['dropped'])
        save(folder/'registration.json', info)
        results[name] = info
    a,b = results['trained'],results['zero']
    if cfg.gs and a['hashes']['S_online'] == b['hashes']['S_online']:
        raise ValueError('Final and zero-update S are identical')
    diff = {k:a[k]-b[k] for k in ('mean_ms','p99_ms','reward','censored')}
    result = dict(seed=seed,case=case,gs=cfg.gs,matched_periods=periods,
                  trained_reproduced_original_delays=True, trained=a,initial=b,trained_minus_initial=diff)
    save(root/'comparison.json',result)
    print(seed,a['mean_ms'],b['mean_ms'],a['p99_ms'],b['p99_ms'],a['reward'],b['reward'],flush=True)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--reference',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--seeds',type=int,nargs='+',default=[20261113,20261117])
    cli.add_argument('--gs',type=int,choices=(0,176),default=176)
    args=cli.parse_args()
    prepare()
    torch.set_num_threads(1)
    for network_seed in args.seeds:
        compare(network_seed,args)
