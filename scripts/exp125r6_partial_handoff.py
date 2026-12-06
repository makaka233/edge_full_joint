"""Read an interrupted five-seed run and publish auditable partial evidence."""
from pathlib import Path
import gzip
import json

from scripts.exp125r6_parallel import ROOT, DOC, SEEDS, read, sha, write
from scripts.exp125r6_report import training_points


def main():
    evidence=DOC/"evidence"
    failures={record["seed"]:record for record in read(ROOT/"formal_failures.json")}
    records={}
    for seed in SEEDS:
        root=ROOT/f"seed{seed}"
        failure=failures[seed]
        error=Path(failure["error_log"])
        error_text=error.read_text(encoding="utf8")
        if failure["code"]==0 or "Capacity MILP failed: 1: Time limit reached" not in error_text:
            raise ValueError(f"Unexpected terminal state for {seed}")
        (evidence/f"seed{seed}.formal_failure.txt").write_text(error_text,encoding="utf8")
        budget=read(root/"physical_budget.json")
        state=read(root/"training_progress.json")
        train=budget["completed_jobs"]["train"]
        raw=list(training_points(root/"raw_steps/train.jsonl"))
        assert [v["global_gs"] for v in raw]==list(range(1,train))
        with gzip.open(evidence/f"seed{seed}.partial_training.json.gz","wt",encoding="utf8") as stream:
            json.dump(raw,stream,allow_nan=False)
        evals={}
        for path in sorted((root/"evaluation").glob("gs*.json")):
            item=read(path)
            evals[item["gs"]]=dict(metrics=item["metrics"],request_identity=item["request_identity"],
                path=path.as_posix(),sha256=sha(path),checkpoint_sha256=item["checkpoint_sha256"])
        assert len({v["request_identity"] for v in evals.values()})==1
        recovery=root/"recovery/train.pt"
        records[seed]=dict(budget=budget,training_GS=train,checkpoint_GS=state["gs"],
            settled_training_GS=len(raw),uncommitted_training_GS=train-state["gs"],evaluations=evals,
            next_candidate_GS=train+1,worker_exit=failure["code"],wall_seconds=failure["wall_seconds"],
            error_log=failure["error_log"],recovery=dict(path=recovery.as_posix(),sha256=sha(recovery),
                bytes=recovery.stat().st_size),local_models={p.name:dict(path=p.as_posix(),bytes=p.stat().st_size,
                sha256=sha(p)) for p in sorted((root/"models").glob("*.pt"))})
    write(evidence/"interrupted_run.json",dict(source=read(ROOT/"manifest.json"),
        attempted_GS=sum(v["budget"]["attempted"] for v in records.values()),
        completed_GS=sum(v["budget"]["completed"] for v in records.values()),
        training_GS=sum(v["training_GS"] for v in records.values()),seeds=records))


if __name__=="__main__":
    main()
