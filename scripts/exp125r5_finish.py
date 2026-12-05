"""Run the already authorized fixed study once, then publish measured evidence."""
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from scripts import exp124_train as engine
from scripts.exp125r4_joint import ROOT
from scripts.exp125r5_report import DOC

BRANCH = "research/exp125r5-joint-training"


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def main():
    engine.ROOT=ROOT
    status=ROOT/"r5_completion.json"
    if status.exists():
        raise FileExistsError("Preserve the existing one-shot orchestration")
    assert git("branch","--show-current")==BRANCH
    assert engine.read(ROOT/"smoke_verified.json")["restored_from_gs"]==8
    engine.write(status,dict(state="running",started_at=engine.now(),budget=436,resume_GS=8))
    code=None
    try:
        code=subprocess.run([sys.executable,"-m","scripts.exp125r4_joint","run"]).returncode
        engine.write(status,dict(state="postprocessing",driver_exit=code,at=engine.now()))
        subprocess.run([sys.executable,"-m","scripts.exp125r5_report","finish"],check=True)
        from scripts.exp125r4_report import protect
        from scripts import exp125r4_report
        exp125r4_report.ROOT=ROOT
        protect()
        evidence=DOC/"evidence"
        for name in ("authorization.json","protocol.json","execution_seal.json","smoke_verified.json",
                     "physical_budget.json","physical_attempts.jsonl","protection.json","paired_evaluation.json",
                     "r5_stdout.log","r5_stderr.log"):
            if (ROOT/name).is_file():
                shutil.copyfile(ROOT/name,evidence/name)
        summary=engine.read(evidence/"summary.json")
        if code!=0:
            with (DOC/"AI_RESEARCH_REVIEW.md").open("a",encoding="utf8") as stream:
                stream.write(f"\n原联合训练入口退出码 {code}。无自动重跑。失败日志位于 evidence/r5_stderr.log。\n")
        changed=git("diff","--cached","--name-only")
        assert not changed, "Preserve unrelated staged work"
        subprocess.run(["git","add","--",DOC.as_posix()],check=True)
        subprocess.run(["git","commit","-m","EXP125R5: retain measured bounded joint training evidence"],check=True)
        sha=git("rev-parse","HEAD")
        subprocess.run(["git","push","-u","origin",BRANCH],check=True)
        assert git("ls-remote","--heads","origin",BRANCH).split()[0]==sha
        engine.write(status,dict(state="complete" if summary["complete"] and code==0 else "partial_evidence_published",
            finished_at=engine.now(),driver_exit=code,physical_budget=summary["budget"],commit=sha))
    except BaseException:
        engine.write(status,dict(state="failed_no_retry",driver_exit=code,at=engine.now(),error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
