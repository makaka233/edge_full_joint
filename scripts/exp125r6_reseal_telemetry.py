"""One-time Windows telemetry repair. No physics or learning is executed."""
from pathlib import Path
import argparse
import shutil
import subprocess

import torch

from scripts import exp124_train as engine
from scripts import exp125_train as driver
from scripts.exp125r6_parallel import ROOT, SEEDS, read, write, sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--recovery-entry",action="store_true")
    args=parser.parse_args()
    first=ROOT/f"seed{SEEDS[0]}"
    rev=ROOT/("recovery_entry_revision.json" if args.recovery_entry else "instrumentation_revision.json")
    assert not rev.exists()
    assert not any((ROOT/f"seed{s}/physical_budget.json").exists() for s in SEEDS[1:])
    budget=read(first/"physical_budget.json")
    assert budget["attempted"]==budget["completed"]==budget["jobs"]["train"]==8
    failed=read(ROOT/"smoke_failures.json")[0]
    marker="Smoke budget exhausted" if args.recovery_entry else "GetProcessMemoryInfo"
    assert marker in Path(failed["error_log"]).read_text(encoding="utf8")
    archive=ROOT/("prerecovery_entry_seal" if args.recovery_entry else "pretelemetry_seal")
    archive.mkdir(exist_ok=True)
    manifest=read(ROOT/"manifest.json")
    auth=read(ROOT/"authorization.json")
    assert auth["manifest_sha256"]==sha(ROOT/"manifest.json")
    for name in ("manifest.json","authorization.json","smoke_failures.json"):
        shutil.copyfile(ROOT/name,archive/name)
    original=first/"recovery/train.pt"
    saved=torch.load(original,map_location="cpu",weights_only=False)
    assert saved["charged"]==8 and driver.tree_digest(saved["learning"])==saved["learning_sha256"]
    saved_path=archive/"seed20350111.gs8.pt"
    shutil.copyfile(original,saved_path)
    assert sha(original)==sha(saved_path)
    new_seals={}
    changes={Path(p).resolve() for p in ("scripts/exp125r6_worker.py","scripts/exp125r6_parallel.py")}
    for seed in SEEDS:
        root=ROOT/f"seed{seed}"
        path=root/"execution_seal.json"
        assert manifest["execution_seal_sha256_by_seed"][str(seed)]==sha(path)
        if seed==SEEDS[0]:
            assert saved["source_sha256"]==sha(path)
        original_seal=read(path)
        assert original_seal["protocol_sha256"]==sha(root/"protocol.json")
        for name,digest in original_seal["files"].items():
            if Path(name).resolve() not in changes and sha(name)!=digest:
                raise RuntimeError(f"Unauthorized source revision: {name}")
        shutil.copyfile(path,archive/f"seed{seed}.execution_seal.json")
        original_seal["files"].update({p:sha(p) for p in original_seal["files"] if Path(p).resolve() in changes})
        write(path,original_seal)
        new_seals[str(seed)]=sha(path)
    manifest["execution_seal_sha256_by_seed"]=new_seals
    manifest["telemetry_revision_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    write(ROOT/"manifest.json",manifest)
    auth.update(manifest_sha256=sha(ROOT/"manifest.json"),execution_seal_sha256_by_seed=new_seals)
    write(ROOT/"authorization.json",auth)
    saved["source_sha256"]=new_seals[str(SEEDS[0])]
    engine.ROOT=first
    engine.io.LOG=first/"io_events.jsonl"
    engine.io.publish(original,saved)
    reloaded=torch.load(original,map_location="cpu",weights_only=False)
    assert reloaded["physical"]==saved["physical"]
    assert driver.tree_digest(reloaded["learning"])==saved["learning_sha256"]
    write(rev,dict(physical_GS=0,serial_wall_seconds=failed["wall_seconds"],checkpoint_before_sha256=sha(saved_path),
        checkpoint_after_sha256=sha(original),changed_metadata="execution seal SHA only",
        status="Telemetry repair preserves original eight charged GS and exact recovery payload"))


if __name__=="__main__":
    main()
