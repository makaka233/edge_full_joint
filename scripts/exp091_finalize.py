"""Finish EXP091 audit/report only. Never call collection, training or evaluation."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.dont_write_bytecode=True
import torch
from scripts import exp091_run as run

OUT=run.ROOT/'finalization_20261129'

def main():
    started=time.perf_counter();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    with run.run_lock(run.RunFiles(run.ROOT,nested=True)):
        # Keep historical failed finalization and the actual terminated process receipt.
        for name in ('status.json','restart_20261129_speed/health.json','restart_20261129_speed/supervisor_result.json'):
            p=run.ROOT/name;q=OUT/('before.'+p.name)
            if not q.exists():q.write_bytes(p.read_bytes())
        contract=run.read(run.ROOT/'research_contract.json')
        assert run.dependencies()==contract['dependencies'],'No change to sealed training/physics execution permitted'
        protected=[run.ROOT/'physical_budget.json',run.ROOT/'gradient_budget.json',run.ROOT/'confirmation_decision.json']
        protected += [run.ROOT/f'seed{s}/{a}/last.pt' for s in run.SEEDS for a in ('A','B')]
        before={p.as_posix():run.digest(p) for p in protected}
        original_read=run.read;flows={};enriched=[]
        def audit_read(path):
            d=original_read(path);path=Path(path)
            if path.parent==run.ROOT/'pairs':
                case=d['transition']['world'];period=d['row']['period'];fp=run.ROOT/f'flows/{case}.json'
                if case not in flows:flows[case]=original_read(fp)
                flow=flows[case]
                assert flow['case']['id']==case
                assert d['row']['trace_sha256']==flow['traces'][period-1]
                count=flow['N'][period-1]
                assert isinstance(count,int) and count>=0
                if 'requests' in d['row']:assert d['row']['requests']==count
                else:
                    # Diagnostic read view only. The original unsettled branch JSON is untouched.
                    d['row']['requests']=count
                    enriched.append(dict(path=path.as_posix(),period=period,requests=count,trace_sha256=d['row']['trace_sha256'],flow=fp.as_posix()))
            return d
        def prohibited(*args,**kwargs):raise RuntimeError('Finalizer forbids new physics/gradients/evaluation')
        run.train=run.collect=run.pretrain=run.evaluate=run.grad_update=prohibited
        run.physics.step=prohibited
        run.read=audit_read
        try:run.complete(contract)
        finally:run.read=original_read
        assert before=={p.as_posix():run.digest(p) for p in protected}
        assert len(enriched)==336,'All registered ordinary branches must be reconciled'
        run.write(OUT/'branch_arrival_count_audit.json',dict(source='same-case arrival trace and exact per-cohort N; not guessed from rate or completion count',
            ordinary_branch_rows_were_unsettled=True,original_branch_files_modified=False,rows=enriched))
        import msvcrt
        probe=OUT/'manifest_lock_probe.lock';probe.write_bytes(b'0');locked_read_failed=False
        with probe.open('r+b') as f:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:
                try:run.digest(probe)
                except PermissionError:locked_read_failed=True
            finally:
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        assert locked_read_failed,'Expected Windows byte-range lock read failure was not reproduced'
        run.plots();run.report()
        audit=run.read(run.ROOT/'completion_audit.json');decision=run.read(run.ROOT/'confirmation_decision.json')
        budget=run.read(run.ROOT/'gradient_budget.json');worlds=run.read(run.ROOT/'world_index.json')
        checks=[json.loads(l) for l in (run.ROOT/'restart_20261129_speed/speed_checks.jsonl').read_text().splitlines()]
        held=run.read(run.ROOT/'holding_analysis.json')
        lines=['# EXP091 最终结论：执行完成，B未通过整组验收，不晋级','',
            '训练和全部适用开发/校准已完成；confirmation按事前规则关闭，并非最终独立测试失败。两配对四臂各3384次真实T更新；D/S始终冻结。',
            'Seed13 B最终平均E2E相对2h增加4.8486%、P99增加15.3711%，出现1个严重Reward槽；Seed17 B平均E2E增加0.5003%，通过基本门槛。不能用两者平均掩盖Seed13失败。',
            '两个B最终模型均被同世界KEEP在平均E2E和总费上同时优于；B也均比A最终模型更慢、更贵。当前证据不支持新约束目标优于旧目标或强简单基线。A两配对虽通过相对2h基本门槛，也没有证明比简单保持策略具有一致额外价值。','',
            '|配对|方法|平均E2E(s)|相对2h|总资源费|相对2h|变化数|严重/截尾/末残留|基本门槛|',
            '|---|---|---:|---:|---:|---:|---:|---|---|']
        for seed in run.SEEDS:
            d=run.read(run.ROOT/f'evaluation/development.{seed}.00.F.json');ref=d['baselines']['2h']
            for name,m in {**d['baselines'],**{a:v['metrics'] for a,v in d['arms'].items()}}.items():
                good=run.evaluate_metrics(m,ref)['basic']
                lines.append(f'|{seed}|{name}|{m["task_e2e"]:.9f}|{100*(m["task_e2e"]/ref["task_e2e"]-1):+.4f}%|{m["total"]:.6f}|{100*(m["total"]/ref["total"]-1):+.4f}%|{m["changes"]}|{m["severe"]}/{m["censored"]}/{m["terminal"]}|{good}|')
        lines += ['','## 保持、可靠性与下一研究判断','',
            'Seed13 B有124h完整保持段，但完整段中位数只有8h；最终负峰在GS168 KEEP，Reward=-24.892446，该cohort平均E2E=2.462897s、P99=9.286635s。截尾与整段终局残留仍为0，不能混称请求失败。',
            'Seed17 B仅在GS11执行一次重部署：完整保持20h，之后316h右删失。这是实际长保持且不是只在最后几槽出现，但只观察到一次调整，尚不足以证明普遍的状态适应能力。',
            '两配对lambda均在第二次调整后降至0。Seed13第二/第四轮有单case超预算、另一case余量抵消；合并约束没有保证逐世界可行。Seed17校准两case均有余量。这些是控制器机制证据，不能单独证明lambda降零导致全部价值/动作问题。',
            '下一轮优先处理“合并校准约束与逐世界可靠性验收不一致”及Seed13末端价值/动作退化，保留成熟D/S和强KEEP/24h参照。当前不扩训、不改Reward、也不进入联合训练；新的观测或约束方法需另行登记。','',
            '## 运行完成与收尾修复','',
            f'共{audit["full_worlds"]}条完整物理轨迹、{audit["single_step_branches"]}个单步分支；实际{audit["actual_gs"]}GS，其中恢复重复8GS；tail={audit["tail_seconds"]}秒。正式逻辑更新{audit["formal_T_updates"]}；额外恢复{budget["reconstruction_attempts"]}、丢弃副本工程{budget["engineering_attempts"]}分别计账。',
            '2026-11-29 22:22已结束全部物理与校准。原监督进程22:23退出码1的原因是完成审计读单步分支的requests字段失败，不是训练失败或速度保护触发。随后manifest试图读取仍被父进程锁住的supervisor.lock，再遇PermissionError。错误日志/原状态原样保留。',
            '修复1：单步分支的当前cohort尚未结算，原row不含requests。只在完成审计的只读视图中，核对相同case、period与完整到达trace哈希后，取既有flows中对应N；不把上一cohort的released_N冒充当前到达数，不改原分支JSON。336条全部核验。',
            '修复2：manifest排除所有*.lock同步文件，不读取运行锁字节。仅改展示/清单函数，其本来就排除在封存执行AST指纹外；训练、物理、原合同指纹仍完全匹配。',
            '本次收尾新增物理GS=0、梯度=0、评价轨迹=0；四个last、两套D/S、物理/梯度预算及confirmation决定保持不变。旧停止报告、原中断错误和恢复额外成本没有删除。',
            f'恢复后{len(checks)}次速度检查全部通过={all(c["passed"] for c in checks)}；后台恢复会话12395.25秒（3.443小时），加此前活动会话4.807小时，累计活动约8.25小时；不含停机等待和本次单独报表修复。',
            '原始逐GS Reward、E2E/P99、更新与校准曲线均已重绘，见本报告后附图。两条开发case不是独立最终泛化证明；新confirmation和EXP088最终流保持未使用。','',
            '复核命令：`python scripts/exp091_finalize.py`（只重算审计/图表/报告，不调用旧all或恢复训练）。原运行入口和速度保护记录继续保留。',
            f'收尾源码提交：{run.physics.env86.source()["commit"]}；本地审计：runs/results/EXP091/finalization_20261129/。最终Git备份回执见该目录backup_receipt.json。','',
            '---','', '以下为全部原始评价表、配置、逐世界数据、覆盖与曲线：','']
        run.REVIEW.write_text('\n'.join(lines)+run.REVIEW.read_text(encoding='utf8'),encoding='utf8')
        report_audit=dict(status='complete',at=run.stamp(),seconds=time.perf_counter()-started,new_physical_gs=0,new_gradients=0,
            protected_files_sha256=before,sealed_dependencies_unchanged=run.dependencies()==contract['dependencies'],
            branch_counts_verified=len(enriched),windows_lock_permission_error_reproduced=locked_read_failed,
            confirmation_opened=decision['opened'],source=run.physics.env86.source())
        run.write(OUT/'audit.json',report_audit);run.manifest()
        assert not any(Path(v['path']).suffix=='.lock' for v in run.read(run.ROOT/'manifest.json')['files'])
        print(json.dumps(dict(status='complete',physical_gs=audit['actual_gs'],formal_updates=audit['formal_T_updates'],confirmation=decision['opened'],postprocess_seconds=time.perf_counter()-started)))

if __name__=='__main__':main()
