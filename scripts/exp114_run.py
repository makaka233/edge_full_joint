"""EXP114: one resource scenario, bounded physical validation, no RL training."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from copy import deepcopy
import json
import numpy as np
import torch
from scripts import exp113_run as runner
from edge_d.resource_catalog import build_tables,normalize_config,adapt,timing_input,product_bytes
from edge_d.user_lifecycle import UserPlan
from edge_joint.adaptive_physics import capacity_ok
from edge_d.placement import decode
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from edge_d._engine.edge_rl.agents import DuelingNetwork
from edge_d._engine.edge_rl.physics import Request,HeuristicScheduler
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.constrained_timing import Network
from comparison.monolithic_service.environment import MeasuredMultistageSimulator,MeasuredMonolithicSimulator,aggregate

ROOT=Path('runs/results/EXP114');DOC=Path('research/EXP114');CONFIG=Path('configs/exp114_resources.json')
read=runner.read;write=runner.write;sha=runner.sha;fp=runner.fp;now=runner.now
BASE=Path('runs/results/EXP113')

def dependencies():
    d=deepcopy(read(BASE/'protocol.json')['dependencies'])
    for path in (CONFIG,Path(__file__),Path('edge_d/resource_catalog.py')):
        d[path.resolve().relative_to(Path.cwd()).as_posix()]=sha(path)
    return d

def world(case,arm):
    env=runner.source_world(case);path=ROOT/f"plans/{case['plan']}.json"
    if not path.exists():UserPlan.generate(read('configs/exp112_lifecycle.json'),case['plan'],case['mode'],env.w.regions).save(path)
    plan=UserPlan.load(path)
    return adapt(env,read(ROOT/'resource_tables.json'),plan,case['offset'],arm)

def verify():
    p=read(ROOT/'protocol.json')
    for path,digest in p['dependencies'].items():assert sha(path)==digest,f'Identity changed: {path}'
    assert sha(ROOT/'resource_tables.json')==p['tables_sha']
    for case in p['cases']:
        assert sha(ROOT/f"plans/{case['plan']}.json")==p['plans'][case['id']]['sha256']
    return p

def bind():
    # Process-local explicit output routing; never edits the historical module.
    runner.ROOT=ROOT;runner.DOC=DOC;runner.CONFIG=CONFIG;runner.verify=verify;runner.world=world
    assert runner.ROOT!=BASE

def prepare():
    if (ROOT/'protocol.json').exists():verify();return
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    base=read(BASE/'protocol.json')
    for path,digest in base['dependencies'].items():assert sha(path)==digest,f'EXP113 source changed: {path}'
    config=normalize_config(read(CONFIG));tables=build_tables(read(BASE/'resource_tables.json'),config)
    write(ROOT/'resource_tables.json',tables)
    cases=deepcopy(base['cases']);plans={}
    for case in cases:
        env=world(case,'multi');path=ROOT/f"plans/{case['plan']}.json"
        plans[case['id']]=dict(identity=env.w.user_plan.identity,sha256=sha(path))
        assert plans[case['id']]==base['plans'][case['id']]
    p=dict(id='EXP114',registered=now(),base_commit=config['base_commit'],cases=cases,arms=['multi','mono'],
       planned_gs=736,hard_attempted_gs=900,tail_seconds=96,gradient_updates=0,
       flows='Reuse EXP113 external keys exactly, resource-only comparison; no seed/result selection',
       parameter_rule='Exactly one configuration; no performance-based reselection or resource sweep',
       retry_rule='No automatic retry; incomplete prefixes require explicit engineering registration',
       layout='Original EXP113 MILP max-min CPU coverage; no replica quota; same saved matrix in all scenarios',
       physical='Original Finish-PF/KKT queues, 24s window, only 8s terminal tail',
       performance='Finite poor performance retained; no performance-triggered stop',
       candidate_normal_ms=[350,450],below_350_allowed=True,
       plans=plans,dependencies=dependencies(),tables_sha=sha(ROOT/'resource_tables.json'),
       capacity_semantics='Pre-populated steady-state retention allocation per replica; no dynamic disk IO or migration modeled',
       sources=config['sources'],assumption_ranges=config['assumption_ranges'])
    write(ROOT/'protocol.json',p)
    write(ROOT/'budget.json',dict(attempted_gs=0,completed_gs=0,tail_seconds=0,events=0,gradient_updates=0,wall_seconds=0,started=None))
    (DOC/'PROTOCOL.md').write_text('''# EXP114预登记协议

本轮仅资源校准，无正式训练、无权重加载、无参数更新。基线EXP113，旧结果只读。
唯一参数文件configs/exp114_resources.json；机器可读协议runs/results/EXP114/protocol.json包含依赖哈希。
先零GS核对资源公式、28/10部署适配、D/S/T输入、结果序列化和报告生成，再执行8GS×2烟测；合格烟测计入正式矩阵。

矩阵与EXP113完全相同，依次multi/mono：稳定烟测8、稳定48、增长末段48（用户计划偏移72）、下降末段48（偏移72）、区域变化48（偏移48）、完整增长168。合计736GS、12次8秒tail=96秒。硬上限900GS，剩余164只允许已登记的必要工程恢复，不自动使用。

所有外生随机键与EXP113共用，便于资源变化直接比较；不是新的独立泛化测试。不换键、不扫资源参数。短回合从空队列开始；完整168步从3500增长至4500，不在中途清队列。24秒代表性业务窗口不等于现实2小时全部请求。

SSD业务规模由独立数据生成率/记录结构/保留期计算，不能从仿真请求外推。物理容量、OS/已有业务占用与管理预留分别登记。保留原CPU/链路/计算工作/通信/Reward/费用系数。两种组织按相同服务总CPU、RAM、SSD定义；聚合一次整体计算、不含内部通信。

MILP测试RAM单独、SSD单独及联合约束；全局与区域覆盖1/2/3副本仅分析可行域，不用作实际配额。物理布局使用原max-min CPU覆盖启发式，12秒求解限时/1%gap，记录界而不将近似解称为严格最优。

按到达归属计算截止惩罚与真实完成，两种口径P99分别保留。请求、原始Reward、负峰、积压全部保存。有限性能失败不停止其他场景，非有限数/守恒/身份错误才停止。350–450ms为正常参考范围，低于350ms保留且不人为放慢。允许SSD硬约束弱，不为预期结果修改业务规模。

冻结指上述显式假设范围内的仿真基准身份，不表示真实设备应用RSS、CPU时间或磁盘IO已经实测。若存在未解决的接口、可行性或物理错误，应判需要进一步校准/不可采用，不能启动长训。
''',encoding='utf8')
    print('Registered EXP114: 736 planned GS; cap 900; no training.')

def static():
    verify();bind()
    if not (ROOT/'static.json').exists():runner.static()
    s=read(ROOT/'static.json');extra={}
    for arm in ('multi','mono'):
        env=world(read(ROOT/'protocol.json')['cases'][0],arm);x=np.asarray(s[arm]['layout']['matrix'],bool)
        assert capacity_ok(x,env.spec,env.capacity)
        slack=env.capacity-x.T@env.spec;fit=env.spec[:,None,:]<=slack[None,:,:]+1e-9;missing=~x
        reasons={'ram_only':missing&~fit[:,:,0]&fit[:,:,1],'ssd_only':missing&fit[:,:,0]&~fit[:,:,1],
                 'both':missing&~fit[:,:,0]&~fit[:,:,1],'fits':missing&fit.all(2)}
        per_region=[]
        for region in range(4):
            ids=env.w.regions==region
            per_region.append(dict(region=region,copies=x[:,ids].sum(1).tolist(),
                **{k:int(v[:,ids].sum()) for k,v in reasons.items()},
                absent_units=np.flatnonzero(~x[:,ids].any(1)).tolist()))
        occ=x.T@env.spec/env.capacity
        extra[arm]=dict(missing_pairs=int(missing.sum()),**{k:int(v.sum()) for k,v in reasons.items()},
          region=per_region,blocked_pairs={k:np.argwhere(v).tolist() for k,v in reasons.items()},
          normalized_ram=float(occ[:,0].sum()/env.N*env.cost['resource_normalizer']),
          normalized_ssd=float(occ[:,1].sum()/env.N*env.cost['resource_normalizer']),
          per_unit_single_fit=(env.spec[:,None,:]<=env.capacity[None,:,:]+1e-9).all(2).sum(1).tolist(),
          layout_hash=fp(x.astype(int).tolist()))
        assert sum(extra[arm][k] for k in reasons)==extra[arm]['missing_pairs']
    write(ROOT/'resource_competition.json',extra)

def preflight():
    p=verify();config=normalize_config(read(CONFIG));tab=read(ROOT/'resource_tables.json');checks=[]
    assert tab==build_tables(read(BASE/'resource_tables.json'),config)
    assert np.isclose(250*1e9/2**30,232.83064365386963)
    assert np.isclose(tab['stages'][2]['cache_bytes'],2800000000)
    assert np.isclose(tab['stages'][18]['cache_bytes'],4737024000)
    assert np.isclose(tab['stages'][27]['cache_bytes'],294400000)
    torch.manual_seed(114)
    for arm in ('multi','mono'):
        env=world(p['cases'][0],arm);d=PlannedPlacementPolicy()
        with torch.inference_mode():latent=d(env).numpy()
        assert latent.shape==(8+env.K*3,)
        x=decode(env,latent[:8],114,True,stage_controls=latent[8:].reshape(env.K,3),link_priced=True).matrix
        assert x.shape==(env.K,32) and capacity_ok(x,env.spec,env.capacity)
        cls=MeasuredMultistageSimulator if arm=='multi' else MeasuredMonolithicSimulator
        sim=cls(env,x,HeuristicScheduler(env.w),0,0,False,observe_placement=True)
        obs,mask=sim.observation(Request(0,Arrival(0.,1,0,0)))
        s=DuelingNetwork(feature_dim=obs.shape[1],mask_center=True)
        with torch.inference_mode():q=s(torch.tensor(obs)[None])
        assert q.shape==(1,32) and torch.isfinite(q).all()
        dem=env.w.node_demand();ctx=dict(previous=dem,anchor=dem,changed=1,executed=1)
        inp,_,raw=timing_input(env,sim,x,ctx,2)
        t=Network();t.encoder[0]=torch.nn.Linear(74,32)
        with torch.inference_mode():tq=t(torch.from_numpy(inp))
        assert tq.shape==(2,) and torch.isfinite(tq).all()
        if arm=='multi':
            from scripts.exp085_run import compact
            assert np.allclose(inp[:48],compact(raw),atol=1e-6)
        # Save/load paths and model tensor identity; no optimizer or gradients.
        state={k:v.clone() for k,v in d.state_dict().items()};clone=PlannedPlacementPolicy();clone.load_state_dict(state)
        assert all(torch.equal(state[k],v) for k,v in clone.state_dict().items())
        sim.verify()
        checks.append(dict(arm=arm,D_input=list(d.features(env).shape),D_output=len(latent),S_input=list(obs.shape),T_input=len(inp),
            decoder_legal=True,zero_event_conservation=True,gradients=0,model_state_roundtrip=True))
    # Serialize and recompute known real completed ledger: no new physical work.
    z=read(BASE/'compact/smoke.multi.json');ledger=read(BASE/z['ledger_file'])
    assert sha(BASE/z['ledger_file'])==z['ledger_sha']
    assert np.isclose(sum(r['penalized_delay'] for r in ledger),z['summary']['penalized_sum'])
    fixture=dict(source='EXP113/smoke.multi',source_sha=z['ledger_sha'],reused_not_new_gs=True,summary=z['summary'])
    write(ROOT/'preflight_fixture.json',fixture);assert read(ROOT/'preflight_fixture.json')==fixture
    write(ROOT/'preflight.json',dict(time=now(),passed=True,interfaces=checks,formula_checks=True,fixture_roundtrip=True,
          new_physical_gs=0,gradient_updates=0,training_entry_not_started=True))
    from scripts.exp114_report import report
    report(preflight=True)
    print('Preflight passed: resource formulas, D/S/T input, decoder, save/load and report; 0 GS.')

def run(smoke=False):
    verify();assert read(ROOT/'preflight.json')['passed'];bind()
    before=read(ROOT/'budget.json')['attempted_gs'];runner.run(smoke)
    p=verify()
    for case in p['cases']:
        for arm in p['arms']:
            path=ROOT/f"compact/{case['id']}.{arm}.json"
            if path.exists():
                z=read(path)
                assert z['matrix_sha']==fp(read(ROOT/'static.json')[arm]['layout']['matrix'])
                original=read(BASE/f"compact/{case['id']}.{arm}.json")
                assert z['trace_hash']==original['trace_hash'],'Exogenous flow differs from EXP113'
    if smoke:
        write(ROOT/'smoke_receipt.json',dict(time=now(),same_exogenous_flow=True,complete=True,new_gs=read(ROOT/'budget.json')['attempted_gs']-before))
    else:
        from scripts.exp114_report import report
        report()

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=['prepare','static','preflight','smoke','run','report']);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='static':static()
    elif a.phase=='preflight':preflight()
    elif a.phase in ('smoke','run'):run(a.phase=='smoke')
    else:
        from scripts.exp114_report import report
        report()
if __name__=='__main__':main()
