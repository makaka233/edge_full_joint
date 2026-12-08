"""Audit hardware and tariff-preserving local alternatives for actual executed native layouts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from edge_joint.adaptive_physics import footprint
from research.DST_ARCHITECTURE_AUDIT.physical_floor import decode_matrix
from .deployment_bottleneck import checksum, resource_counts
from .opportunity import csv_rows, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    resources = Path('runs/results/EXP114/resource_tables.json')
    table = json.loads(resources.read_text())
    env = SimpleNamespace(spec=np.array([[r['ram'],r['ssd']] for r in table['stages']]),
                          capacity=np.array([[r['available_ram'],r['available_ssd']] for r in table['nodes']]),
                          N=len(table['nodes']),cost=table['cost'])
    cache, stats, proofs = {}, [], []
    for case in ('923','924','925','926'):
        for seed in (20261113, 20261117):
            for gs in (0,32,704):
                folder=args.frozen/f'native_{seed}_{gs}_{case}'
                summary=json.loads((folder/'summary.json').read_text())
                windows=folder/'windows.csv'
                if checksum(windows)!=summary['windows_sha256']:
                    raise ValueError(f'Unverified original measurements at {folder}')
                with windows.open(newline='') as stream:
                    rows=list(csv.DictReader(stream))
                if len(rows)!=168 or sum(int(r['requests']) for r in rows)!=summary['requests']:
                    raise ValueError('Incomplete native ledger')
                visits = Counter(r['active_matrix'] for r in rows)
                hold_costs = {r['active_matrix']:float(r['holding_cost']) for r in rows}
                for packed,n in visits.items():
                    if packed not in cache:
                        matrix=decode_matrix(packed,(len(env.spec),env.N))
                        paid=(168*env.cost['holding_weight']+env.cost['switch_weight'])*footprint(env,matrix)
                        cache[packed]=resource_counts(env,matrix,paid)
                    held=cache[packed]['tariff']*env.cost['holding_weight']/(168*env.cost['holding_weight']+env.cost['switch_weight'])
                    if not np.isclose(held,hold_costs[packed],atol=1e-10,rtol=1e-10):
                        raise ValueError('Resource table and charged original holding fee disagree')
                out={'case':case,'seed':seed,'gs':gs,'periods':len(rows),'unique_active':len(visits)}
                for key in ('replicas','ram_mean_fraction','ram_peak_fraction','ssd_peak_fraction','hardware_legal_additions',
                            'hardware_and_tariff_legal_swaps','same_stage_relocations_within_cap'):
                    values=np.array([cache[r['active_matrix']][key] for r in rows])
                    out[key+'_min']=float(values.min())
                    out[key+'_mean']=float(values.mean())
                    out[key+'_max']=float(values.max())
                stats.append(out)
                proofs.append(dict(case=case,seed=seed,gs=gs,windows_sha256=summary['windows_sha256'],trace=summary['trace'],
                                   external=summary['external'],requests=summary['requests']))
    csv_rows(root/'native_local_space.csv',stats)
    write_json(root/'native_local_space_verification.json',dict(sources=proofs,unique_matrices=len(cache),
               physical_windows=sum(r['periods'] for r in stats),catalog_sha256=checksum(resources),
               accounting='Non-increasing holding fee equals the non-increasing opening-plus-static-holding tariff. '
                          'Online switching fees are not included in the candidate counts. Counts cannot measure improvement.'))


if __name__=='__main__':
    main()
