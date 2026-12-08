"""Conditional GS0 factorial at a measured congestion failure, with fixed installed counts."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.D_LEARNED.policy import center_initial_cell_scores,decode_scores
from scripts import exp115_parallel,exp115_train
from .opportunity import csv_rows,write_json
from .prior_free_initial import csv_read,sha


def adjusted_matrix(env,scores,wanted):
    """Threshold only by achieved count; the ordered scores and hard feasibility stay fixed."""
    flat=np.sort(scores.astype(np.float64).ravel())[::-1]
    def at(k):
        if k==0:level=flat[0]+1
        elif k==len(flat):level=flat[-1]-1
        else:level=(flat[k-1]+flat[k])/2
        return decode_scores(env,scores.astype(np.float64)-level).matrix,float(level)
    lo,hi=0,len(flat)
    while lo<hi:
        mid=(lo+hi)//2
        if at(mid)[0].sum()<wanted:lo=mid+1
        else:hi=mid
    m,lev=at(lo)
    if int(m.sum())!=wanted:raise ValueError('Target count is unreachable under this fixed ranking')
    return m,lev,lo


def run(root,native_root):
    r=root/'prior_free_initial';out=r/'count_location_factorial';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);native.install('multi')
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    demand=exp115_train.make_case(20390512,'test',924,h=168)
    import json
    ck=native_root/'snapshots'/'20261117'/'0.pt'
    records=[]
    for ranking,arm in [('original','prior_free_25'),('centered','prior_free_center25')]:
        path=r/f'924_20261117_{arm}_cold'
        ref=json.loads((path/'summary.json').read_bytes());history=csv_read(path/'windows.csv')
        assert sha(path/'windows.csv')==ref['windows']
        for count in (201,217):
            with TemporaryDirectory(dir=out) as tmp,patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
                native.ROOT=Path(tmp);env=native.world(demand,spec);env.w.t=0
                learner,_=restored(ck);before=learner.hashes()
                bias=learner.d.cell_bias.detach()
                scores=(center_initial_cell_scores(bias) if ranking=='centered' else bias).numpy()
                mask,threshold,accepted=adjusted_matrix(env,scores,count)
                encoded=matrix_hex(mask);active=len(np.flatnonzero(mask[26]))
                label=f'{ranking}_{count}';rows=[];diag=(ranking=='original' and count==201) or (ranking=='centered' and count==217)
                if diag:
                    assert encoded==ref['matrix']
                    m=ref;rows=history
                    source_sha=ref['windows']
                else:
                    result=physical_evaluation(learner,demand,spec,periods=16,policy='keep',
                                               placement_transform=lambda e,m,t:mask)
                    assert result['trace_hash']==ref['trace'] and learner.hashes()==before and result['new_T_updates']==0
                    rr=result['rows'];ext=result['external_step_hashes'];me=result['metrics']
                    for v,e,b in zip(rr,ext,history,strict=True):
                        assert (v['period'],v['requests'],v['trace_sha256'],e)==(int(b['period']),int(b['requests']),b['trace'],b['external'])
                        assert v['active_matrix']==encoded
                        rows.append(dict(period=v['period'],requests=v['requests'],reward_raw=v['reward_raw'],mean_ms=1000*v['e2e_penalized'],
                            censored=v['censored'],drops=v['drops'],holding=v['holding_cost'],switch=v['switch_cost'],
                            backlog_in=v['backlog_in'],backlog_out=v['backlog_out'],action=v['action'],matrix=encoded,
                            external=e,trace=v['trace_sha256']))
                    m=dict(requests=me['requests'],reward=me['reward'],mean_ms=1000*me['task_penalized'],p99_ms=1000*me['p99'],
                        fee=me['total'],severe=me['severe'],censored=me['censored'],dropped=me['dropped'],terminal=me['terminal'])
                    csv_rows(out/f'{label}.csv',rows);source_sha=sha(out/f'{label}.csv')
                meta={k:m[k] for k in ('requests','reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal')}
                assert meta['requests']==ref['requests'] and all(x['action']=='KEEP' for x in rows[1:])
                records.append(dict(ranking=ranking,installed_count=int(mask.sum()),stage26_replicas=active,
                        stage26_hosts=' '.join(map(str,np.flatnonzero(mask[26]))),threshold=threshold,positive_ranks=accepted,
                        covered_stage_regions=sum(int(mask[:,env.w.regions==q].any(axis=1).sum()) for q in range(4)),
                        **meta,worst_reward=min(float(x['reward_raw']) for x in rows),peak_boundary_backlog=max(int(x['backlog_out']) for x in rows),
                        measurements='matched_registered_diagonal' if diag else 'fresh_physical_off_diagonal',
                        matrix_hex=encoded,request_trace=ref['trace'],checkpoint_sha256=sha(ck),windows_sha256=source_sha))
    csv_rows(out/'factorial.csv',records)
    write_json(out/'verification.json',dict(frozen_seed=20261117,case=924,horizon=16,dispatch='original cold GS0',
                rank_source='identical original GS0 cell intercepts; one-time row-column centering and population-SD restoration in second ranking',
                count_rule='Threshold selected by installed-count equality without access to outcomes. Diagonal threshold can vary inside an interval giving exactly the original matrix.',
                original_weights=sha(ck),all_same_request_trace=records[0]['request_trace'],conditions=records))
    print('Validated two registered diagonals and two new count-matched physical interventions.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/tmp/paired_dispatch'))
    p.add_argument('--native-root',type=Path,default=Path('/tmp/factual_dst/native'))
    a=p.parse_args();run(a.root.resolve(),a.native_root.resolve())
