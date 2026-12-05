"""One-shot zero-GS completion after an existing runner exits; no agent polling."""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import json
import subprocess
import sys
import time
import traceback
from scripts.exp125_guard import write,stamp,sha

ROOT=Path('runs/results/EXP125R2')
VALUE=ROOT/'value_replay_v2'
DOC=Path('research/EXP125R2')
BRANCH='research/exp125r2-horizon-value'


def wait_existing_process(pid):
    # WaitForSingleObject blocks this background helper in the OS. It does not
    # poll training progress, issue model calls, or rerun the training process.
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x00100000|0x1000,False,pid)
    if not handle:
        if ctypes.get_last_error()==87:return None  # already exited; validate all completed outputs below
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if kernel.WaitForSingleObject(handle,0xffffffff)!=0:raise ctypes.WinError(ctypes.get_last_error())
        code=wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)):raise ctypes.WinError(ctypes.get_last_error())
        return code.value
    finally:kernel.CloseHandle(handle)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runner-pid',type=int,required=True)
    parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    started=time.time();steps=[];status=ROOT/'completion_status.json'
    if status.exists():raise FileExistsError('Existing completion identity must be preserved')
    def save(state,**extra):write(status,dict(experiment='EXP125R2',at=stamp(),state=state,
        runner_pid=args.runner_pid,new_physical_GS=0,stage_B_authorized=False,stage_C_authorized=False,steps=steps,**extra))
    def run(module):
        save('postprocessing',current=module)
        tick=time.time();subprocess.run([sys.executable,'-m',module],check=True)
        steps.append(dict(module=module,seconds=time.time()-tick,completed=stamp()))
    try:
        save('waiting_for_existing_runner')
        exit_code=wait_existing_process(args.runner_pid)
        if exit_code not in (None,0):raise RuntimeError(f'Original replay exited with {exit_code}; no retry or budget extension')
        from scripts.exp125r2_value_replay import ARMS,JOBS
        summaries=[json.loads((VALUE/f'{a}.{j}'/'summary.json').read_text('utf8')) for a in ARMS for j in JOBS]
        if sum(s['updates'] for s in summaries)!=1008:raise RuntimeError('Incomplete fixed optimizer budget')
        if sum(s['sample_presentations'] for s in summaries)!=88704:raise RuntimeError('Unexpected sample presentation budget')
        for command in (
            ['scripts.exp125r2_value_replay','--external'],
            ['scripts.exp125r2_value_diagnostics'],
            ['scripts.exp125r2_value_report'],
            ['scripts.exp125r2_value_plots'],
            ['scripts.exp125r2_target_audit'],
            ['scripts.exp125r2_guard','after']):
            save('postprocessing',current=' '.join(command));tick=time.time()
            subprocess.run([sys.executable,'-m',*command],check=True)
            steps.append(dict(module=' '.join(command),seconds=time.time()-tick,completed=stamp()))
        write(ROOT/'completion_identity.json',dict(completed=stamp(),source_commit='03f8b5bb41d8877aedeec063a8cae73fe9802c86',
            optimizer_updates=1008,sample_presentations=88704,unique_training_history=2016,
            frozen_external_history=672,new_physical_GS=0,protocol_sha256=sha(VALUE/'protocol.json'),
            note='No manual progress polling after user instruction; existing process was waited on by the OS.'))
        run('scripts.exp125r2_acceptance');run('scripts.exp125r2_handoff')
        gate=json.loads((ROOT/'stage_a_gate.json').read_text('utf8'))
        save('computation_completed',stage_a_passed=gate['passed'],elapsed_helper_seconds=time.time()-started)
        run('scripts.exp125r2_package_evidence')
        if args.publish:
            def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
            if git('branch','--show-current')!=BRANCH:raise RuntimeError('Branch changed; refuse to commit another branch')
            selected=['edge_joint/core_value.py','edge_joint/causal_value.py','edge_joint/value_weighting.py','scripts/exp125_train.py']
            selected += [p.as_posix() for p in Path('scripts').glob('exp125r2_*.py')]
            selected += [p.as_posix() for p in Path('tests').glob('test_exp125r2*.py')]
            selected += [p.as_posix() for p in DOC.rglob('*') if p.is_file()]
            allowed=set(selected)
            staged=git('diff','--cached','--name-only').splitlines()
            if any(p not in allowed for p in staged):raise RuntimeError('Unrelated staged changes; preserving them')
            # Small batches avoid Windows command-line length limits for figures.
            for i in range(0,len(selected),40):subprocess.run(['git','add','--',*selected[i:i+40]],check=True)
            subprocess.run(['git','commit','-m','EXP125R2: preserve four-arm zero-GS results, gates and research handoff'],check=True)
            evidence_commit=git('rev-parse','HEAD')
            identity=dict(experiment='EXP125R2',source_commit='03f8b5bb41d8877aedeec063a8cae73fe9802c86',
                evidence_commit=evidence_commit,branch=BRANCH,stage_a_passed=gate['passed'],new_physical_GS=0,
                push_status='Actual push/remote verification is recorded in local completion_status.json')
            write(DOC/'evidence/delivery_identity.json',identity);write(ROOT/'delivery_identity.json',identity)
            subprocess.run(['git','add','--',str(DOC/'evidence/delivery_identity.json')],check=True)
            subprocess.run(['git','commit','-m','EXP125R2: record final evidence commit identity'],check=True)
            head=git('rev-parse','HEAD')
            subprocess.run(['git','push','-u','origin',f'HEAD:refs/heads/{BRANCH}'],check=True)
            remote=git('ls-remote','--heads','origin',BRANCH).split()[0]
            if head!=remote:raise RuntimeError('Remote commit does not match completed evidence')
            save('completed_and_pushed',stage_a_passed=gate['passed'],head=head,evidence_commit=evidence_commit,
                 elapsed_helper_seconds=time.time()-started)
        else:save('completed_local',stage_a_passed=gate['passed'])
    except BaseException:
        save('failed_no_retry',error=traceback.format_exc())
        raise


if __name__=='__main__':main()
