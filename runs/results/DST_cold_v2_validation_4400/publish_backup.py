"""Back up the living experiment and the independently frozen evaluation to GitHub."""

from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import sleep


PROJECT = Path.cwd()
TRAIN = Path("runs/results/DST_cold_v2_4400")
CONTROL = Path("runs/results/DST_cold_v2_validation_4400")
INTERIM = CONTROL / "interim_evaluation"
BACKUP = CONTROL / "github_backup"
HANDOFF = Path("research/COLD_START/AI_RESEARCH_REVIEW.md")
SOURCE = "2d86f127effbe9536f611ed1dc4d9065115ccd0e"
REF = "refs/heads/backup/cold-start-scheduling-4400-20261208"
SUFFIXES = (".json", ".jsonl", ".log", ".png", ".py", ".csv")
LIMIT = 16 * 1024**2


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args, env=None):
    return subprocess.check_output(["git", *args], env=env).decode("utf-8").strip()


def train_candidates():
    yield from TRAIN.rglob("*")
    for name in ("registration.json", "status.json", "supervisor.pid.json", "preflight-tests.log",
                 "training.log", "supervisor.stdout.log", "supervisor.stderr.log", "supervise.py",
                 "run_interim_evaluation.py", "publish_backup.py"):
        yield CONTROL / name


def eval_candidates(points):
    for name in ("registration.json", "status.json", "summary.json"):
        yield INTERIM / name
    yield from INTERIM.glob("batch_*.log")
    for folder in (INTERIM / "results").glob("*/*/joint*"):
        if int(folder.name[5:]) in points:
            yield from folder.rglob("*")


def snapshot(stage, candidates):
    stage.mkdir(parents=True, exist_ok=False)
    files, omitted = {}, {}
    for path in sorted(candidates):
        if not path.is_file() or path.is_symlink():
            continue
        size = path.stat().st_size
        rel = path.as_posix()
        if "plans" in path.parts or size > LIMIT or (
                path.suffix not in SUFFIXES and path.name != "requests.jsonl.gz"):
            omitted[rel] = size
            continue
        data = path.read_bytes()
        if len(data) > LIMIT:
            omitted[rel] = len(data)
            continue
        if path.suffix == ".json":
            json.loads(data)
        elif path.suffix == ".jsonl":
            if data and not data.endswith(b"\n"):
                data = data[:data.rfind(b"\n")+1]
            for line in data.splitlines():
                json.loads(line)
        elif path.name == "requests.jsonl.gz":
            gzip.decompress(data)
        dest = stage / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        files[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return files, omitted


def summary_markdown(stage, training, evaluation):
    title = "# 冷启动调度 4,400 GS 正式训练备份\n\n"
    notes = [f"训练与冻结评价源码为 `{SOURCE}`。",
             f"训练取样时间为 {training['captured']}。\n",
             "| 种子 | 取样时已记录 GS |", "| --- | ---: |"]
    notes.extend(f"| {seed} | {gs} |" for seed, gs in training["progress"].items())
    notes += ["", "训练仍在独立进程中继续。备份含主训练结算、日志、配对证据、检查点身份和计划指纹。"
              "模型、优化器与回放检查点、重复的完整计划缓存以及大型文件存于原本地目录。",
              "", "[训练证据](../../runs/results/DST_cold_v2_4400/) · "
              "[训练备份清单](../../runs/results/DST_cold_v2_validation_4400/training_backup_manifest.json)", ""]
    if evaluation:
        notes += ["## 独立冻结评价", "", "两条独立需求逐请求核对身份。每个检查点按五种子等权平均，"
                  "每条轨迹为 16 个物理窗口并保留原尾窗。", "",
                  "| 需求 | GS | 惩罚 E2E（ms） | P99（ms） | 截尾数 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        notes.extend(f"| {r['case']} | {r['gs']} | {r['penalized_ms']:.3f} | {r['p99_ms']:.3f} | {r['censored']} |"
                     for r in evaluation["paired_seed_means"])
        notes += ["", "[冻结评价原始证据与汇总](../../runs/results/DST_cold_v2_validation_4400/interim_evaluation/)", ""]
    else:
        notes += ["独立冻结评价已单独启动，核验通过的结果会追加到本备份分支。", ""]
    path = stage / HANDOFF
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(title + "\n".join(notes), encoding="utf-8")


def publish(stage, parent, included, label):
    env = dict(os.environ, GIT_INDEX_FILE=str((BACKUP / "index").resolve()),
               GIT_DIR=str((PROJECT / ".git").resolve()), GIT_WORK_TREE=str(stage.resolve()), GIT_TERMINAL_PROMPT="0")
    git("read-tree", parent, env=env)
    names = sorted(included | {HANDOFF.as_posix()})
    # Pathspecs are explicit and NUL-separated, avoiding the live worktree and command length limits.
    subprocess.run(["git", "-c", "core.autocrlf=false", "add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"],
                   cwd=stage, env=env, input=b"".join(name.encode()+b"\0" for name in names), check=True)
    listed = git("ls-files", "--stage", "-z", "--", "runs/results", HANDOFF.as_posix(), env=env)
    entries = {line.split("\t",1)[1]: line.split()[1] for line in listed.split("\0") if line}
    for name in names:
        data = (stage / name).read_bytes()
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if entries[name] != oid:
            raise ValueError(f"Git index changed artifact bytes: {name}")
    git("diff", "--cached", "--check", "--", HANDOFF.as_posix(), env=env)
    commit = git("commit-tree", git("write-tree", env=env), "-p", parent, "-m", label, env=env)
    subprocess.run(["git", "push", "origin", f"{commit}:{REF}"], check=True)
    if git("ls-remote", "--exit-code", "--refs", "origin", REF).split()[0] != commit:
        raise ValueError(f"GitHub did not report backed-up commit {commit}")
    return commit


def main():
    BACKUP.mkdir(exist_ok=False)
    if git("rev-parse", "HEAD") != SOURCE:
        raise ValueError("The current source does not match the training registration")
    if git("ls-remote", "--refs", "origin", REF):
        raise ValueError("Select an unused backup branch before publishing the initial snapshot")
    stage = BACKUP / "training"
    captured = now()
    files, skipped = snapshot(stage, train_candidates())
    progress = {}
    for w in sorted((stage / TRAIN / "training/workers/paired").iterdir()):
        row = read(w / "progress.json")
        progress[w.name] = row["counts"]["steps"] + row["cycle"] * 168 + row["period"]
    training = dict(source=SOURCE, captured=captured, progress=progress, file_count=len(files),
                    total_bytes=sum(v["bytes"] for v in files.values()), files=files, omitted=skipped)
    training_manifest = CONTROL / "training_backup_manifest.json"
    write(stage / training_manifest, training)
    summary_markdown(stage, training, None)
    commit = publish(stage, SOURCE, set(files) | {training_manifest.as_posix()},
                     "COLD_START: back up live five-seed training evidence without weights")
    state = dict(branch=REF.removeprefix("refs/heads/"), training_commit=commit, training_progress=progress,
                 training_files=len(files), training_bytes=training["total_bytes"], updated=now(),
                 evaluation="waiting", evaluation_points=[])
    write(BACKUP / "publication.json", state)
    while True:
        sleep(15)
        if not (INTERIM / "status.json").is_file():
            continue
        status = read(INTERIM / "status.json")
        terminal = status["phase"] in ("failed", "complete")
        summary = INTERIM / "summary.json"
        data = read(summary) if summary.exists() else None
        points = data["completed_points"] if data else []
        if points and points != state["evaluation_points"] and (not state["evaluation_points"] or terminal):
            stage = BACKUP / ("evaluation_final" if terminal else "evaluation_first")
            files, skipped = snapshot(stage, eval_candidates(points))
            # Bind the staged summary to the exact verified checkpoint set selected above.
            write(stage / summary, data)
            raw = (stage / summary).read_bytes()
            files[summary.as_posix()] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            manifest = INTERIM / ("final_backup_manifest.json" if terminal else "first_backup_manifest.json")
            write(stage / manifest, dict(source=SOURCE, captured=now(), points=points, files=files, omitted=skipped))
            summary_markdown(stage, training, data)
            commit = publish(stage, commit, set(files) | {manifest.as_posix()},
                             "COLD_START: back up verified independent checkpoint evaluations")
            state.update(evaluation_commit=commit, evaluation_points=points, evaluation_files=len(files), updated=now())
        if terminal:
            state.update(evaluation=status["phase"], updated=now())
        elif state["evaluation_points"]:
            state.update(evaluation="first_results_published", updated=now())
        write(BACKUP / "publication.json", state)
        if terminal:
            break


if __name__ == "__main__":
    main()
