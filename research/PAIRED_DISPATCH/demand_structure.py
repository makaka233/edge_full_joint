"""Describe spatial demand and the static-layout opportunity on signed frozen arrivals."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok, solo_delay_bounds
from research.DST_ARCHITECTURE_AUDIT.physical_floor import decode_matrix
from scripts import exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, SEEDS


def csv_read(path):
    with path.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def share(count):
    return count / count.sum()


def tv(a, b):
    return float(.5*np.abs(share(a)-share(b)).sum())


def top(count, k):
    return np.argsort(-count, kind='stable')[:k]


def weighted_q(values, weights, quantile):
    order = np.argsort(values.ravel(), kind='stable')
    cum = weights.ravel()[order].cumsum()
    return float(values.ravel()[order[np.searchsorted(cum, quantile*cum[-1])]])


def profiles(case, kind, counts, split, layout_costs, rule_i, broad, local, labels, block_rows, profile_rows):
    """Compare eight-window blocks without treating their observations as IID."""
    counts = counts.reshape(len(counts), -1)
    split = split.reshape(len(split), -1)
    blocks = counts.reshape(21, 8, -1).sum(axis=1)
    k = counts.shape[-1] // 5
    opening = top(blocks[0], k)
    previous = None
    output = []
    for i, block in enumerate(blocks):
        seg = counts[i*8:i*8+8]
        half = split[i*8:i*8+8].sum(axis=0)
        leading = top(block, k)
        row = dict(case=case, grouping=kind, block=i+1, first_window=8*i+1, last_window=8*i+8,
                   requests=int(block.sum()), top_quintile_cells=k,
                   top_quintile_mass=share(block)[leading].sum(), opening_top_quintile_mass=share(block)[opening].sum(),
                   opening_top_quintile_overlap=len(set(opening)&set(leading))/k,
                   largest_cell=labels[leading[0]], largest_cell_share=share(block)[leading[0]],
                   tv_from_opening=tv(block, blocks[0]), tv_from_previous=None if i==0 else tv(block, previous),
                   previous_top_quintile_overlap=None if i==0 else len(set(leading)&set(top(previous, k)))/k,
                   tv_first4_last4=tv(seg[:4].sum(axis=0),seg[4:].sum(axis=0)),
                   tv_previous_last4_current_first4=None if i==0 else tv(counts[(i-1)*8+4:i*8].sum(axis=0),seg[:4].sum(axis=0)),
                   tv_within_block_random_halves=tv(half, block-half))
        if layout_costs is not None:
            values = block @ layout_costs.T / block.sum()
            gap = layout_costs[rule_i]-broad
            row.update(rule_minus_all_nodes_solo_ms=np.average(gap, weights=block),
                       best_observed_solo_ms=values.min(), rule_solo_ms=values[rule_i],
                       all_nodes_solo_ms=np.average(broad, weights=block), best_layout=int(np.argmin(values)),
                       rule_all_stages_available_in_arrival_region=np.average(local,weights=block))
        output.append(row)
        for j, amount in enumerate(block):
            profile_rows.append(dict(case=case,grouping=kind,block=i+1,cell=labels[j],requests=int(amount),
                                     fraction=float(share(block)[j])))
        previous = block
    block_rows.extend(output)
    near = [r['tv_from_previous'] for r in output[1:]]
    change = [r['largest_cell'] for r in output]
    maxrun = curr = 1
    for a,b in zip(change, change[1:]):
        curr = curr+1 if a==b else 1
        maxrun=max(maxrun,curr)
    return dict(cells=counts.shape[1], top_quintile_cells=k, adjacent_block_tv_mean=np.mean(near),
                adjacent_block_tv_max=max(near), maximum_tv_from_opening=max(r['tv_from_opening'] for r in output),
                mean_tv_from_opening_after_block1=np.mean([r['tv_from_opening'] for r in output[1:]]),
                mean_within_block_4v4_tv=np.mean([r['tv_first4_last4'] for r in output]),
                mean_across_boundary_4v4_tv=np.mean([r['tv_previous_last4_current_first4'] for r in output[1:]]),
                random_split_half_block_tv=np.mean([r['tv_within_block_random_halves'] for r in output]),
                mean_top_quintile_mass=np.mean([r['top_quintile_mass'] for r in output]),
                mean_opening_top_quintile_mass_after_block1=np.mean([r['opening_top_quintile_mass'] for r in output[1:]]),
                mean_top_quintile_mass_after_block1=np.mean([r['top_quintile_mass'] for r in output[1:]]),
                mean_consecutive_top_quintile_overlap=np.mean([r['previous_top_quintile_overlap'] for r in output[1:]]),
                mean_opening_top_quintile_overlap_after_block1=np.mean([r['opening_top_quintile_overlap'] for r in output[1:]]),
                top1_changes=sum(a!=b for a,b in zip(change, change[1:])), top1_longest_run_blocks=maxrun)


def run_case(case, frozen, manifest, out):
    folder = frozen/f'cap10.5_{SEEDS[0]}_0_{case}'
    rule_rows = csv_read(folder/'windows.csv')
    rule = rule_rows[0]['active_matrix']
    assert {r['active_matrix'] for r in rule_rows} == {rule}
    sources = [folder] + [frozen/f'native_{s}_{g}_{case}' for s in SEEDS for g in (32,368,704)]
    mats = set()
    receipts = {}
    for path in sources:
        signed = manifest['cells'][path.name]
        assert signed['windows'] == digest(path/'windows.csv')
        rows = csv_read(path/'windows.csv')
        assert [r['external_sha256'] for r in rows] == [r['external_sha256'] for r in rule_rows]
        mats.update(r['active_matrix'] for r in rows)
        receipts[path.name] = signed['windows']
    matrices = [rule] + sorted(mats-{rule})
    seed, index, periods = CASES[case]
    assert periods == 168
    with TemporaryDirectory(dir=out) as tmp:
        native.ROOT=Path(tmp)
        env = native._world(exp115_train.make_case(seed,'test',index,h=periods),
                            native.read('runs/results/EXP112/protocol.json')['candidate'])
        world=env.w
        reg=world.regions.copy()
        K,N=env.K,env.N
        H=len(world.c.services)
        available_all=np.ones((K,N),bool)
        broad=1000*solo_delay_bounds(world,available_all)
        fixed=decode_matrix(rule,(K,N))
        local=np.array([[all(fixed[stage,reg==reg[access]].any() for stage in chain)
                         for chain in world.c.services] for access in range(N)])
        values=[]
        matrix_rows=[]
        for num, key in enumerate(matrices):
            mask=decode_matrix(key,(K,N))
            assert capacity_ok(mask,env.spec,env.capacity) and mask.any(axis=1).all()
            cost=1000*solo_delay_bounds(world,mask)
            values.append(cost.ravel())
            matrix_rows.append(dict(case=case,layout_id=num,replicas=int(mask.sum()),matrix_hex=key))
        values=np.asarray(values)
        counts=np.zeros((periods,N,H),np.int64)
        half=np.zeros_like(counts)
        rng=np.random.default_rng(918324 + int(case))
        audit=[]
        for t,row in enumerate(rule_rows):
            a=world.arrivals(24*t,24*(t+1),None)
            fingerprint=native.c.r.fp([[int(r.user),int(r.access),int(r.service),round(r.time-24*t,9)] for r in a])
            assert (int(row['period']),int(row['requests']),row['external_sha256'])==(t+1,len(a),fingerprint)
            take=rng.integers(0,2,len(a))
            for item,h in zip(a,take,strict=True):
                counts[t,item.access,item.service]+=1
                half[t,item.access,item.service]+=h
            audit.append(dict(case=case,period=t+1,requests=len(a),external_sha256=fingerprint))
            if t+1<periods:
                world.advance()
                world.t=(t+1)*24
        np.testing.assert_array_equal(broad,1000*solo_delay_bounds(world, available_all))
        np.testing.assert_array_equal(values[0],(1000*solo_delay_bounds(world,fixed)).ravel())
    num_regions=int(reg.max())+1
    assert (N,H,num_regions)==(32,10,4)
    regional=np.stack([counts[:,reg==r].sum(axis=1) for r in range(num_regions)],axis=1)
    regional_half=np.stack([half[:,reg==r].sum(axis=1) for r in range(num_regions)],axis=1)
    b_rows,p_rows=[],[]
    result={}
    for key, series, split, size in [('region_service',regional,regional_half,num_regions),
                                     ('access_service',counts,half,N)]:
        info=(values,0,broad.ravel(),local.ravel()) if key=='access_service' else (None,None,None,None)
        result[key]=profiles(case,key,series,split,*info,
                             [f'{j}/{s}' for j in range(size) for s in range(H)],b_rows,p_rows)
    count=counts.sum(axis=0).ravel()
    gap=values[0]-broad.ravel()
    assert gap.min()>=-1e-9
    blk=counts.reshape(21,8,-1).sum(axis=1)
    costs=(blk@values.T)/blk.sum(axis=1)[:,None]
    aggregate=np.average(costs,axis=0,weights=blk.sum(axis=1))
    best=int(np.argmin(aggregate)); dynamic=float(np.average(costs.min(axis=1),weights=blk.sum(axis=1)))
    swaps=np.argmin(costs,axis=1)
    result.update(requests=int(count.sum()),source_windows_sha256=receipts,fixed_rule_replicas=int(fixed.sum()),
                  observed_feasible_layouts=len(matrices),fixed_rule_sha256=hashlib.sha256(bytes.fromhex(rule)).hexdigest(),
                  fixed_rule_solo_mean_ms=aggregate[0],all_locations_relaxed_solo_mean_ms=np.average(broad.ravel(),weights=count),
                  rule_solo_gap_mean_ms=np.average(gap,weights=count),rule_solo_gap_median_ms=weighted_q(gap,count,.5),
                  rule_solo_gap_p95_ms=weighted_q(gap,count,.95),rule_solo_gap_p99_ms=weighted_q(gap,count,.99),
                  fraction_within_ms_of_all_locations={str(e):np.average(gap<=e+1e-9,weights=count) for e in (1,5,10,20)},
                  fraction_within_5pct_of_all_locations=np.average(gap<=.05*broad.ravel()+1e-9,weights=count),
                  full_chain_stages_represented_in_access_region=np.average(local.ravel(),weights=count),
                  best_fixed_in_observed_family_solo_ms=aggregate[best],best_fixed_layout_id=best,
                  block_best_in_observed_family_solo_ms=dynamic,
                  best_static_minus_dynamic_ms=aggregate[best]-dynamic,
                  rule_minus_best_static_ms=aggregate[0]-aggregate[best],
                  rule_minus_dynamic_ms=aggregate[0]-dynamic,best_block_layout_changes=int(np.sum(swaps[1:]!=swaps[:-1])),
                  different_best_block_layouts=len(set(map(int,swaps))))
    layout_cost_rows=[dict(case=case,block=b+1,requests=int(blk[b].sum()),layout_id=j,solo_mean_ms=costs[b,j])
                      for b in range(21) for j in range(len(matrices))]
    geography=[dict(case=case,access=node,region=int(reg[node]),service=svc,
                    all_locations_relaxed_solo_ms=broad[node,svc],rule_solo_ms=values[0,node*H+svc],
                    all_chain_stages_in_access_region=int(local[node,svc])) for node in range(N) for svc in range(H)]
    window_counts=[dict(case=case,period=t+1,access=node,region=int(reg[node]),
                        **{f'service_{svc}':int(counts[t,node,svc]) for svc in range(H)})
                   for t in range(periods) for node in range(N)]
    return result,b_rows,p_rows,matrix_rows,layout_cost_rows,geography,window_counts,audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    prepare();native.install('multi')
    manifest=json.loads((args.root/'control_verification.json').read_bytes())
    summary={}; combined=[[] for _ in range(7)]
    for c in ('923','924','925','926'):
        summary[c],*rows=run_case(c,args.root/'frozen',manifest,out)
        for body,more in zip(combined,rows,strict=True):
            body.extend(more)
    for k,rows in zip(('blocks','counts','layouts','layout_costs','solo_geography','window_access_service','request_hashes'),combined,strict=True):
        csv_write(out/f'{k}.csv',rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Checked',len(combined[-1]),'arrival hashes and',sum(x['requests'] for x in summary.values()),
          'requests across four uninterrupted demand trajectories.',flush=True)


if __name__=='__main__':
    main()
