"""Immutable batch journal + versioned native/Adam snapshots. One writer per run."""
from contextlib import contextmanager
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

import torch
from training.credit169 import check
from training.live168 import convert, digest


def encode(d):
    return json.dumps(d,ensure_ascii=True,allow_nan=False,separators=(",",":"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,data):
    tmp = path.with_name("."+uuid4().hex)
    tmp.write_text(encode(data),encoding="utf8")
    for i in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i==19:
                raise
            time.sleep(.05)


def hashed(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
        return h.hexdigest()


def files(path):
    return {p.relative_to(path).as_posix():hashed(p) for p in path.rglob("*")
            if p.is_file() and p!=path/"commit.json"}


@contextmanager
def lock(run):
    with (run/"writer.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        yield


def name(n):
    return f"batch-{n:06d}"


def candidates(run):
    return sorted((run/"checkpoints").glob("batch-[0-9][0-9][0-9][0-9][0-9][0-9]"),reverse=True)


def locate(run,selected=None,verify_raw=True):
    for p in candidates(run):
        if selected and p.name!=selected:
            continue
        try:
            meta = read(p/"commit.json")
            check(meta["files"]==files(p) and "learning.pt" in meta["files"],"checkpoint digest")
            check(name(len(meta["journal"]))==p.name,"commit index")
            if verify_raw:
                for k,stamp in enumerate(meta["journal"],1):
                    chunk = run/"records"/name(k)
                    check(chunk.is_dir() and digest(files(chunk))==stamp,"journal "+str(k))
            check(meta["identity"]==digest(read(run/"identity.json")) and
                  meta["config"]==digest(read(run/"config.json")),"manifest identity")
            return p,meta
        except (OSError,ValueError,KeyError,TypeError) as e:
            print("REJECT",p.name,str(e),flush=True)
            if selected:
                raise
    raise ValueError("no complete matching checkpoint")


def quarantine(run,path):
    if path.exists():
        path.rename(run/"orphan"/(path.name+"-"+uuid4().hex))


def resume_journal(run,path,meta):
    # Never overwrite a newer valid training commit.
    check(locate(run)[0]==path,"a newer valid checkpoint exists")
    for file,size in meta["offsets"].items():
        check(file in LOGS,"log name")
        p = run/file
        check(p.stat().st_size>=size,"short log")
        if p.stat().st_size>size:
            with p.open("r+b") as f:
                f.seek(size)
                (run/"orphan"/(uuid4().hex+"-"+file)).write_bytes(f.read())
                f.truncate(size)
    for p in candidates(run)+list((run/"records").glob("batch-*")):
        if p.name>path.name:
            quarantine(run,p)
    return meta["journal"]


LOGS = ("actions.jsonl","settlements.jsonl","episodes.jsonl","updates.jsonl")


def commit(run,tr,journal,logs=None,raw=None,start=None):
    t = time.perf_counter()
    n = tr.m["batches"]
    check(len(journal)+int(logs is not None)==n,"journal sequence")
    target = run/"checkpoints"/name(n)
    temp = target.with_name("pending-"+uuid4().hex)
    temp.mkdir()
    tr.save(temp)
    hashes = files(temp)
    size = sum(p.stat().st_size for p in temp.rglob("*") if p.is_file())/2**20
    if logs is not None:
        chunk = run/"records"/name(n)
        chunk.mkdir()
        torch.save(convert(raw,True),chunk/"trajectory.pt")
        u = logs["updates"][0]
        u.update(snapshot_mib=size,save_s=time.perf_counter()-t,
                 wall_s=time.perf_counter()-start,throughput=len(logs["actions"])/(time.perf_counter()-start))
        for group,items in logs.items():
            data = "".join(encode(dict(row,run=run.name,batch=n,kind=u["kind"],
                              actor_version=u["progress"]["accepted"]-int(bool(u["proposal"] and u["proposal"]["accepted"])),
                              critic_version=n-1))+"\n" for row in items).encode()
            (chunk/(group+".jsonl")).write_bytes(data)
            with (run/(group+".jsonl")).open("ab") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        journal.append(digest(files(chunk)))
    offsets = {f:(run/f).stat().st_size for f in LOGS}
    write(temp/"commit.json",dict(files=hashes,journal=journal,identity=tr.source,
          config=digest(tr.c),offsets=offsets))
    temp.rename(target)
    for old in candidates(run)[tr.c["keep"]:]:
        # Prune only our own checkpoint directories. Raw trajectories are permanent.
        if old.parent==target.parent and not old.is_symlink() and (old/"commit.json").is_file():
            shutil.rmtree(old)
    return target


def lines(run,group,meta):
    f = group+".jsonl"
    with (run/f).open("rb") as stream:
        return [json.loads(x) for x in stream.read(meta["offsets"][f]).splitlines()]
