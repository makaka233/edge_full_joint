"""Resume EXP091 after the documented Windows atomic-replace interruption.

No changes to the sealed physics, objective, cases, or final logical update counts.
The 30 lost, already-attempted updates are reconstructed and counted separately.
"""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True
import argparse
from copy import deepcopy
import json
import os
import time
import torch
from scripts import exp091_run as run

ROOT = run.ROOT.resolve()
RECOVERY = ROOT / 'recovery_20261129'
RAW_REPLACE = os.replace


def replace_retry(src, dst, *, implementation=RAW_REPLACE, sleep=time.sleep):
    """Retry only transient Windows replacement errors, never optimizer updates."""
    if not Path(dst).resolve().is_relative_to(ROOT):
        return implementation(src, dst)
    for attempt in range(9):
        try:
            return implementation(src, dst)
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 8:
                raise
            event = dict(at=run.stamp(), destination=str(Path(dst).resolve().relative_to(ROOT)),
                         attempt=attempt + 1, winerror=exc.winerror)
            RECOVERY.mkdir(parents=True, exist_ok=True)
            with (RECOVERY/'io_retries.jsonl').open('a', encoding='utf8') as f:
                f.write(json.dumps(event)+'\n')
            sleep(min(.02 * 2**attempt, .5))


def check_identity():
    contract = run.read(ROOT/'research_contract.json')
    if run.dependencies() != contract['dependencies']:
        raise RuntimeError('Sealed execution dependencies changed; recovery refused')
    for seed in run.SEEDS:
        model = contract['models'][str(seed)]
        assert run.digest(Path(model['path'])) == model['sha256']
        assert run.physics.frozen_hashes(run.physics.frozen(seed)) == model['tensors']
        shared = run.read(ROOT/f'seed{seed}/shared_replay.json')
        assert len(shared['transitions']) == 1074
        assert run.fp(shared['transitions']) == shared['hash']
    return contract


def prepare():
    """Zero new physics; bounded reconstruction of exactly updates 257..286."""
    RECOVERY.mkdir(parents=True, exist_ok=True)
    contract = check_identity()
    receipt = ROOT/'recovery_audit.json'
    if receipt.exists() and run.read(receipt).get('status') == 'complete':
        old = run.read(receipt)
        assert old['contract'] == run.fp(contract)
        assert old['adapter_sha256'] == run.digest(Path(__file__))
        print('EXP091 recovery already complete; using saved progress', flush=True)
        return
    with run.run_lock(run.RunFiles(run.ROOT, nested=True)):
        budget = run.read(ROOT/'gradient_budget.json')
        physical = run.read(ROOT/'physical_budget.json')
        assert physical['attempted_gs'] == physical['completed_gs'] == 2160
        assert physical['inflight'] is None
        checkpoint = ROOT/'seed20261113/A/pretrain.resume.pt'
        original = RECOVERY/'pretrain.update256.original.pt'
        registration = RECOVERY/'registration.json'
        if not registration.exists():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert saved['agent']['meta']['updates'] == 256
            assert budget == dict(formal_attempts=286, engineering_attempts=5)
            attempts = [json.loads(l) for l in (ROOT/'gradient_attempts.jsonl').read_text(encoding='utf8').splitlines()]
            formal = [a for a in attempts if not a['engineering']]
            assert len(formal) == 286
            assert [a['logical_update'] for a in formal] == list(range(1, 287))
            assert all(a['seed'] == 20261113 and a['arm'] == 'A' and a['stage'] == 'shared' for a in formal)
            original.write_bytes(checkpoint.read_bytes())
            for name in ('status.json', 'gradient_budget.json', 'gradient_attempts.jsonl', 'physical_budget.json'):
                (RECOVERY/('before.'+name)).write_bytes((ROOT/name).read_bytes())
            run.write(registration, dict(contract=run.fp(contract), checkpoint_sha256=run.digest(original),
                adapter_sha256=run.digest(Path(__file__)), source=run.physics.env86.source(),
                checkpoint_update=256, recorded_update=286, reconstruction_limit=30,
                final_logical_updates_per_arm=3384, final_logical_updates_total=13536,
                additional_physical_gs=0, authorization='User requested EXP091 resume after the documented failure',
                accounting='Original 30 unsaved executions remain in gradient_attempts; reconstruction is additional real compute, separately logged, not additional policy training steps.',
                at=run.stamp()))
        else:
            assert run.read(registration)['adapter_sha256'] == run.digest(Path(__file__))
        scales = run.read(ROOT/'sealed_scales.json')['20261113']
        agent = run.make_agent(contract, 20261113, 'A', scales)
        partial = RECOVERY/'reconstruction.resume.pt'
        state = torch.load(partial if partial.exists() else original, map_location='cpu', weights_only=True)
        assert state['contract'] == run.fp(contract)
        agent.restore(state['agent'])
        attempts_file = RECOVERY/'reconstruction_updates.jsonl'
        previous = [json.loads(l) for l in attempts_file.read_text(encoding='utf8').splitlines()] if attempts_file.exists() else []
        assert len(previous) == agent.updates - 256, 'Interrupted reconstruction must be audited, not silently repeated'
        started = time.perf_counter()
        while agent.updates < 286:
            if len(previous) >= 30:
                raise RuntimeError('Registered reconstruction limit exhausted')
            row = agent.update()
            run.publish(partial, dict(contract=run.fp(contract), agent=agent.state()))
            record = dict(**row, seed=20261113, arm='A', purpose='reconstruct_unsaved_update', at=run.stamp())
            run.append(attempts_file, [record]); previous.append(record)
        assert agent.updates == 286 and agent.regular_syncs == 4 and len(previous) == 30
        run.publish(checkpoint, dict(contract=run.fp(contract), agent=agent.state()))
        # Two disposable optimizer steps stay inside the original eight-step engineering cap.
        probe_path = RECOVERY/'engineering.json'
        if not probe_path.exists():
            copies = [run.make_agent(contract, 20261113, 'A', scales) for _ in range(2)]
            for a in copies:
                a.restore(torch.load(checkpoint, map_location='cpu', weights_only=True)['agent'])
            logs = [run.grad_update(a, 20261113, 'recovery_restore_probe', engineering=True) for a in copies]
            assert logs[0] == logs[1] and run.audit90.prior.equal_tree(copies[0].state(), copies[1].state())
            # Fault injection exercises retry semantics without touching a real run artifact.
            calls = []
            def transient(src, dst):
                calls.append(1)
                if len(calls) < 3:
                    error = PermissionError('injected transient replacement failure'); error.winerror = 5
                    raise error
                return 'success'
            assert replace_retry(ROOT/'unused.tmp', ROOT/'unused.json', implementation=transient, sleep=lambda _:None) == 'success'
            run.write(probe_path, dict(next_update_restore_exact=True, disposable_updates=2,
                                      injected_replace_failures=2, retry_succeeded=True, physical_gs=0))
        budget = run.read(ROOT/'gradient_budget.json')
        assert budget['formal_attempts'] == 286 and budget['engineering_attempts'] == 7
        budget['reconstruction_attempts'] = 30
        run.write(ROOT/'gradient_budget.json', budget)
        audit = dict(status='complete', contract=run.fp(contract), adapter_sha256=run.digest(Path(__file__)),
            restored_update=286, saved_update_before=256, reconstruction_optimizer_steps=30,
            formal_logical_budget_unchanged=13536, additional_physical_gs=0,
            engineering_attempts_total=7, recovered_checkpoint_sha256=run.digest(checkpoint),
            reconstruction_seconds=time.perf_counter()-started,
            maximum_total_formal_and_reconstruction_executions=13566,
            interpretation='30 additional recovery executions are real cost, not extra logical training steps; no new worlds or labels.',
            at=run.stamp())
        run.write(receipt, audit)
        print(json.dumps(audit), flush=True)


def install_runtime():
    """I/O-only adapter, separately fingerprinted; original execution files untouched."""
    os.replace = replace_retry
    original_update, original_report, original_progress = run.grad_update, run.report, run.progress
    def durable_update(agent, seed, stage, engineering=False):
        result = original_update(agent, seed, stage, engineering)
        if not engineering and stage == 'shared' and agent.updates % 8 == 0:
            contract = run.read(ROOT/'research_contract.json')
            run.publish(ROOT/f'seed{seed}/{agent.arm}/pretrain.resume.pt',
                        dict(contract=run.fp(contract), agent=agent.state()))
        return result
    def report():
        original_report()
        if (ROOT/'recovery_audit.json').exists():
            audit = run.read(ROOT/'recovery_audit.json')
            with run.REVIEW.open('a', encoding='utf8') as f:
                f.write('\n\n## 2026-11-29 中断恢复\n\n')
                f.write('12条共享物理采集保留，不重跑。第256次检查点恢复到第286次：额外重算30次未落盘更新，独立计入恢复开销。')
                f.write('正式模型每臂仍为3384次、合计13536次逻辑更新；全部正式执行加恢复最多13566次，另有7次丢弃副本工程更新。')
                f.write('这30次是恢复造成的额外实际计算，不冒充零开销或新增训练收益。\n\n')
                f.write('仅增加有界Windows文件替换重试和共享预训练每8次保存；未改原算法、目标、物理、已登记案例或原合同。')
                f.write('适配器身份及原错误、原检查点见 recovery_audit.json / recovery_20261129/。\n\n')
                f.write('恢复入口：`python scripts/exp091_resume.py --phase all --backup`。\n\n')
                f.write('```json\n'+json.dumps(audit, ensure_ascii=False, indent=2)+'\n```\n')
    def progress(stage):
        original_progress(stage)
        path = ROOT/'progress.json'
        data = run.read(path); budget = run.read(ROOT/'gradient_budget.json')
        data['reconstruction_optimizer_steps'] = budget.get('reconstruction_attempts', 0)
        data['actual_formal_plus_reconstruction_executions'] = budget['formal_attempts'] + data['reconstruction_optimizer_steps']
        run.write(path, data)
    run.grad_update, run.report, run.progress = durable_update, report, progress


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--prepare-only', action='store_true')
    args, remaining = parser.parse_known_args()
    torch.set_num_threads(1)
    os.replace = replace_retry
    prepare()
    install_runtime()
    if args.prepare_only:
        run.report()
        return
    sys.argv = [sys.argv[0], *remaining]
    run.main()


if __name__ == '__main__':
    main()
