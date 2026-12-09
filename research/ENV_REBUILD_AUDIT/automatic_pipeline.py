"""Event-driven completion, stage gates, bounded physical workers and publication."""
import argparse,ctypes,json,os,subprocess,sys,traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import threading

def main():
    p=argparse.ArgumentParser();p.add_argument('--history',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    a.runtime.mkdir(parents=True,exist_ok=True)
    lock=a.runtime/'automatic_pipeline.lock';lock.open('x').write(str(os.getpid()))
    status=a.runtime/'pipeline_status.json';mutex=threading.Lock()
    def stamp():return datetime.now(timezone.utc).isoformat()
    def state(phase,**kw):
        content=dict(phase=phase,pid=os.getpid(),updated_utc=stamp(),**kw)
        temp=status.with_suffix('.tmp');temp.write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(status)
        print(json.dumps(content,ensure_ascii=False),flush=True)
    def command(name,argv):
        log=a.runtime/f'auto_{name}.log'
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,creationflags=0x08000000 if os.name=='nt' else 0)
        with mutex,(a.runtime/'pipeline_commands.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(time=stamp(),name=name,command=argv,returncode=child.returncode,log=str(log)),ensure_ascii=False)+'\n')
        if child.returncode:raise RuntimeError(f'{name} failed ({child.returncode}); see {log}')
    def module(name,mod,*args):command(name,[sys.executable,'-X','utf8','-m',mod,*map(str,args)])
    def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
    def publish(name,message):
        if git('branch','--show-current')!='research/env-rebuild-audit-46676':raise RuntimeError('Unexpected branch; refusing publication')
        command(name+'_core_identity',['git','diff','--exit-code','46676aa13c1702d09ba8d23ab5a6f89f88ebd87c','--','configs','edge_d','edge_s','edge_joint','scripts','tests','comparison','requirements.txt','run.ps1','run.sh'])
        command(name+'_stage_source',['git','add','--','research/ENV_REBUILD_AUDIT'])
        command(name+'_stage_evidence',['git','add','-f','--','runs/results/ENV_REBUILD_AUDIT'])
        command(name+'_commit',['git','commit','-m',message])
        command(name+'_push',['git','push','origin','HEAD:refs/heads/research/env-rebuild-audit-46676'])
        return git('rev-parse','HEAD')
    try:
        state('waiting_for_registered_R1_runs',expected_runs=36,mechanism='Windows filesystem change notification, no repeated chat polling')
        root=a.runtime/'R1_PLACEMENT_VALUE'
        def complete():
            paths=list(root.glob('*/receipt.json'))
            if len(paths)!=36:return False
            try:return all(json.loads(x.read_bytes())['windows']==168 for x in paths)
            except (ValueError,KeyError):return False
        if not complete():
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.FindFirstChangeNotificationW.argtypes=[ctypes.c_wchar_p,ctypes.c_int,ctypes.c_uint32];kernel.FindFirstChangeNotificationW.restype=ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.WaitForSingleObject.restype=ctypes.c_uint32
            kernel.FindNextChangeNotification.argtypes=[ctypes.c_void_p];kernel.FindCloseChangeNotification.argtypes=[ctypes.c_void_p]
            handle=kernel.FindFirstChangeNotificationW(str(root.resolve()),True,0x1|0x10)
            if handle in (None,ctypes.c_void_p(-1).value):raise ctypes.WinError(ctypes.get_last_error())
            try:
                while not complete():
                    failures=list(root.glob('*/failure.txt'))
                    if failures:raise RuntimeError(f'R1 failed evidence: {failures}')
                    result=kernel.WaitForSingleObject(handle,3600000)
                    if result!=0:raise RuntimeError('R1 completion notification timed out or failed; no downstream run launched')
                    kernel.FindNextChangeNotification(handle)
            finally:kernel.FindCloseChangeNotification(handle)
        state('R1_verification')
        module('r1_verify','research.ENV_REBUILD_AUDIT.summarize_r1','--runtime',root)
        module('r1_proxy','research.ENV_REBUILD_AUDIT.proxy_search_audit','--runtime',root)
        module('r1_report','research.ENV_REBUILD_AUDIT.write_reports','--runtime',a.runtime,'--phase','r1')
        module('r1_export','research.ENV_REBUILD_AUDIT.export_evidence','--runtime',a.runtime)
        r1sha=publish('r1','ENV_REBUILD_AUDIT R1: complete continuous placement diagnostics and retain failures')
        state('R2_physical_evaluation',r1_acceptance=True,r1_commit=r1sha,max_windows=3088,training_windows=0,parallel_workers=2)
        def seed_work(seed):
            module(f'r2_ablation_{seed}','research.ENV_REBUILD_AUDIT.r2_run','--seed',seed,'--history',a.history,'--r1',root,'--output',a.runtime/'R2_AGENT_CONTRIBUTIONS')
            module(f'r2_forks_{seed}','research.ENV_REBUILD_AUDIT.r2_counterfactual','--seed',seed,'--history',a.history,'--output',a.runtime/'R2_COUNTERFACTUAL'/str(seed))
        with ThreadPoolExecutor(max_workers=2) as workers:
            results=[workers.submit(seed_work,seed) for seed in (20261113,20261117)]
            for result in results:result.result()
        state('R2_verification_and_reports',r1_commit=r1sha)
        module('r2_verify','research.ENV_REBUILD_AUDIT.summarize_r2','--runtime',a.runtime/'R2_AGENT_CONTRIBUTIONS','--counter',a.runtime/'R2_COUNTERFACTUAL')
        command('replay_test',[sys.executable,'-X','utf8','-m','pytest','-q','research/ENV_REBUILD_AUDIT/test_replay_routing.py'])
        module('final_reports','research.ENV_REBUILD_AUDIT.write_reports','--runtime',a.runtime,'--phase','all')
        module('final_export','research.ENV_REBUILD_AUDIT.export_evidence','--runtime',a.runtime)
        sha=publish('final','ENV_REBUILD_AUDIT R2: complete frozen agent ablations and causal timing diagnosis')
        state('complete',r1_commit=r1sha,final_commit=sha,branch='research/env-rebuild-audit-46676',training_windows=0,report=str(Path('research/ENV_REBUILD_AUDIT/FINAL_DIAGNOSIS.md').resolve()))
    except BaseException:
        failure=traceback.format_exc();(a.runtime/'pipeline_failure.txt').write_text(failure,encoding='utf-8')
        state('failed',reason=failure,downstream_stopped=True)
        raise
if __name__=='__main__':main()
