"""Physics-only GS0 factorial and audit of the legacy positive-score placement decoder."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint,solo_delay_bounds
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.D_LEARNED.policy import decode_scores
from research.S_LATENCY.dispatch import DispatchWeights,policy_context
from scripts import exp115_parallel,exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES,SEEDS
from .opportunity import csv_rows,write_json

HORIZON=16
PROTOCOL=dict(seeds=SEEDS,cases=['923','924'],phase=0,periods=HORIZON,
              placement=['native','prior_free','prior_free_25','prior_free_center25'],dispatch=['cold','physics'],
              timing='Keep actual opening matrix; historical native 0-GS also keeps it on these same traces.',
              center_treatment='Single additional p=.25 treatment: subtract initialized score means by stage and by host, restore original population SD; apply once, no quota or physical coordinates used.',
              decoder_null='128 fixed independent Gaussian score matrices per distinct capacity table with seed 892183. All-zero scores tested as a separate exact tie case.',
              scope='Same external windows and true eight-second terminal settlement. Descriptive previously used workloads; no training or hypothesis selection on these trajectories.')


def csv_read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def present_matrix(env, matrix, demand):
    all_nodes=np.ones_like(matrix)
    unrestricted=1000*solo_delay_bounds(env.w,all_nodes)
    cost=1000*solo_delay_bounds(env.w,matrix)
    reg=env.w.regions
    regions=[matrix[:,reg==r].any(axis=1) for r in range(4)]
    coverage=np.array([[all(regions[reg[node]][k] for k in chain) for chain in env.w.c.services] for node in range(env.N)])
    fp=footprint(env,matrix)
    return dict(replicas=int(matrix.sum()),min_stage_replicas=int(matrix.sum(axis=1).min()),
                max_stage_replicas=int(matrix.sum(axis=1).max()),active_nodes=int(matrix.any(axis=0).sum()),
                covered_stage_regions=int(np.sum(regions)),total_stage_regions=env.K*4,
                full_chain_in_arrival_region=np.average(coverage,weights=demand),
                stage_min_by_region=[int(matrix[:,reg==r].sum(axis=1).min()) for r in range(4)],
                replica_count_by_region=[int(matrix[:,reg==r].sum()) for r in range(4)],
                weight_fraction_exact_relaxed_solo=np.average(np.abs(cost-unrestricted)<=1e-9,weights=demand),
                mean_solo_gap_ms=np.average(cost-unrestricted,weights=demand),footprint=fp,
                initial_holding=fp*env.cost['holding_weight'],initial_bootstrap=fp*env.cost['switch_weight'],matrix=matrix_hex(matrix))


def audit(root,native_root,out):
    """Measure native weights directly; the bias-only equality is then checked in the prior-free run."""
    root=root.resolve();native_root=native_root.resolve();out.mkdir(parents=True,exist_ok=True)
    prepare();native.install('multi');torch.set_num_threads(1)
    count_rows=csv_read(root/'demand_structure/window_access_service.csv')
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    audit_rows=[];nulls={}
    for case in CASES:
        seed,index,h=CASES[case];demand=exp115_train.make_case(seed,'test',index,h=h)
        with TemporaryDirectory(dir=out) as temp:
            native.ROOT=Path(temp);env=native._world(demand,spec);env.w.t=0
            counts=np.array([[int(r[f'service_{j}']) for j in range(10)] for r in count_rows if
                             r['case']==case and int(r['period'])<=HORIZON]).reshape(HORIZON,32,10).sum(axis=0)
            geom=hashlib.sha256(env.spec.tobytes()+env.capacity.tobytes()).hexdigest()
            if geom not in nulls:
                rng=np.random.default_rng(892183);draws=[]
                for sample in range(128):
                    z=rng.normal(0,.75,(env.K,env.N)); projected=decode_scores(env,z).matrix
                    draws.append(dict(draw=sample,positive_scores=int((z>0).sum()),projected_replicas=int(projected.sum()),
                                      positive_not_selected=int(((z>0)&~projected).sum()),negative_for_coverage=int(((z<=0)&projected).sum())))
                nulls[geom]=dict(draws=draws,zero_equal_scores_replicas=int(decode_scores(env,np.zeros((28,32))).matrix.sum()),
                                 capacity=env.capacity.tolist(),stage_footprints=env.spec.tolist())
            for model in SEEDS:
                ck=native_root/'snapshots'/str(model)/'0.pt'; learner,_=restored(ck)
                with torch.no_grad():
                    raw=learner.d(env).numpy().reshape(28,32);bias=learner.d.cell_bias.detach().numpy()
                from research.D_LEARNED.policy import center_initial_cell_scores
                centered=center_initial_cell_scores(torch.from_numpy(bias)).detach().numpy()
                for arm,z in [('native',raw),('bias_only',bias),('bias_only_25',bias-np.float32(.75*.6744897501960817)),
                              ('centered_25',centered-np.float32(.75*.6744897501960817))]:
                    place=decode_scores(env,z);mat=place.matrix
                    record=present_matrix(env,mat,counts)
                    record.update(case=case,seed=model,arm=arm,stage_host_scores=int(z.size),positives=int((z>0).sum()),
                                  positive_not_selected=int(((z>0)&~mat).sum()),non_positive_for_coverage=int(((z<=0)&mat).sum()),
                                  fallback=bool(place.coverage_fallback),
                                  score_mean=float(z.mean()),score_sd=float(z.std()),bias_sd=float(bias.std()),
                                  residual_rms=float(np.mean((z-bias)**2)**.5),max_abs_residual=float(np.abs(z-bias).max()),
                                  different_signs_from_bias=int(((z>0)!=(bias>0)).sum()),geometry=geom,
                                  checkpoint=sha(ck),changed_from_native=int((mat!=decode_scores(env,raw).matrix).sum()))
                    if arm=='native':
                        ref=csv_read(root/'frozen'/f'native_{model}_0_{case}'/'windows.csv')[0]
                        assert record['matrix']==ref['active_matrix'] and abs(record['initial_holding']-float(ref['holding_cost']))<1e-10
                    audit_rows.append(record)
            rule=csv_read(root/'frozen'/f'cap10.5_{SEEDS[0]}_0_{case}'/'windows.csv')[0]
            mask=np.unpackbits(np.frombuffer(bytes.fromhex(rule['active_matrix']),dtype='uint8')).reshape(28,32).astype(bool)
            audit_rows.append(dict(case=case,arm='cap10.5',**present_matrix(env,mask,counts)))
    write_json(out/'initialization.json',dict(protocol=PROTOCOL,rows=audit_rows,neutral=nulls))
    print('Verified opening scores and installed matrices for all eight native checkpoints/case pairs.',flush=True)


def run_cell(job):
    root,native_root,out,case,seed,placement,dispatch=job
    folder=out/f'{case}_{seed}_{placement}_{dispatch}';folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);native.install('multi')
    ck=native_root/'snapshots'/str(seed)/'0.pt'
    refdir=root/'onset/cold/frozen'/f'native_{seed}_0_{case}'
    historical=json.loads((refdir/'summary.json').read_bytes()); reference=csv_read(refdir/'windows.csv')
    assert len(reference)==HORIZON and sha(refdir/'windows.csv')==historical['windows_sha256']
    expected=[(int(r['period']),int(r['requests']),r['trace_sha256'],r['external_sha256']) for r in reference]
    caseseed,index,h=CASES[case]; demand=exp115_train.make_case(caseseed,'test',index,h=h)
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    with TemporaryDirectory(dir=folder) as tmp, ExitStack() as stack:
        native.ROOT=Path(tmp)
        stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()))
        learner,_=restored(ck)
        before=learner.hashes()
        bias=learner.d.cell_bias.detach().clone()
        if placement!='native':
            from research.D_LEARNED.policy import install_prior_free
            do_center=(placement=='prior_free_center25')
            install_prior_free(learner, initial_active_probability=.5 if placement=='prior_free' else .25,
                               centered_initial_scores=do_center)
            if do_center:
                from research.D_LEARNED.policy import center_initial_cell_scores
                bias=center_initial_cell_scores(bias)
            assert torch.equal(bias,learner.d.cell_bias.detach())
        hashes=learner.hashes()
        assert all(hashes[k]==v for k,v in before.items() if k!='D')
        assert learner.s.updates==0 and learner.s.online.cold_temperature==.5
        env=native.world(demand,spec); env.w.t=0
        with torch.no_grad():scores=learner.d(env).numpy().reshape(28,32)
        if placement!='native':np.testing.assert_array_equal(scores,(bias-learner.d.finish.detach()).numpy())
        expected_mat=matrix_hex(decode_scores(env,scores).matrix)
        if dispatch=='physics':
            stack.enter_context(patch.object(learner.s,'observe_dispatch',None))
            stack.enter_context(policy_context(learner,DispatchWeights()))
        result=physical_evaluation(learner,demand,spec,periods=HORIZON,policy='keep')
        assert learner.hashes()==hashes and result['train'] is False and result['new_T_updates']==0
        rr=result['rows']; ext=result['external_step_hashes']
        actual=[(r['period'],r['requests'],r['trace_sha256'],e) for r,e in zip(rr,ext,strict=True)]
        assert expected==actual and result['trace_hash']==historical['trace']
        assert all(r['active_matrix']==expected_mat for r in rr)
        assert [r['action'] for r in rr]==['BOOTSTRAP']+['KEEP']*(HORIZON-1)
        m=result['metrics']
        metrics=dict(reward=m['reward'],mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],fee=m['total'],
                     severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'],
                     requests=m['requests'])
        if placement=='native' and dispatch=='cold':
            for k,v in metrics.items():np.testing.assert_allclose(v,historical[k],rtol=1e-11,atol=1e-10)
        rows=[dict(period=r['period'],requests=r['requests'],reward_raw=r['reward_raw'],mean_ms=1000*r['e2e_penalized'],
                   censored=r['censored'],drops=r['drops'],holding=r['holding_cost'],switch=r['switch_cost'],
                   backlog_in=r['backlog_in'],backlog_out=r['backlog_out'],action=r['action'],matrix=r['active_matrix'],
                   external=e,trace=r['trace_sha256']) for r,e in zip(rr,ext,strict=True)]
        csv_rows(folder/'windows.csv',rows)
        write_json(folder/'summary.json',dict(case=case,seed=seed,placement=placement,dispatch=dispatch,gs=0,
                   horizons=HORIZON,matrix=expected_mat,trace=result['trace_hash'],historical_reference=sha(refdir/'summary.json'),
                   windows=sha(folder/'windows.csv'),checkpoint=sha(ck),pretrained=False,hashes=hashes,**metrics))
    print(case,seed,placement,dispatch,'done',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('audit','physical'))
    p.add_argument('--root',type=Path,default=Path('/tmp/paired_dispatch'))
    p.add_argument('--native-root',type=Path,default=Path('/tmp/factual_dst/native'))
    p.add_argument('--output',type=Path,default=Path('/tmp/paired_dispatch/prior_free_initial'))
    p.add_argument('--placement',choices=('native','prior_free','prior_free_25','prior_free_center25'),nargs='+',default=['native','prior_free','prior_free_25','prior_free_center25'])
    p.add_argument('--workers',type=int,default=2,choices=(1,2));a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.phase=='audit':
        audit(a.root,a.native_root,out);return
    prepare()
    jobs=[(a.root.resolve(),a.native_root.resolve(),out,c,s,d,h) for d in a.placement for c in PROTOCOL['cases'] for s in SEEDS for h in PROTOCOL['dispatch']]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run_cell,jobs))


if __name__=='__main__':
    main()
