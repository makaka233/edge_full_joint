"""Local release packager. Does not run training, inference, or a simulation."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
import torch

ROOT = Path("runs/results/REBUILD146")
BASE = "96560e20bd3b8731b9d4582dd18f23ec0add4dc6"
REF = "refs/heads/rebuild/REBUILD146"
DLL = Path("runs/results/REBUILD130/recovery/tail.dll")
SOURCES = {
    "REBUILD133/12401/A/policy-096.pt":"ecde28f49e4ffea573f8d2f1bc1a78a711b35aea7b65d3921197d55582e051bc",
    "REBUILD139/12401-flow/policy.pt":"7c086f4ab88539fbeaad6df7e5df120fbaa18f7c60904b2adec05f558769d43d",
    "REBUILD145/models/12401-expanded.npz":"e87f6fb49841805a8f1ce4f3adc6b4e549987fadb61c788714088336980f554e"
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def pack():
    assert __debug__ and not git("status","--porcelain","--untracked-files=no")
    commit = git("rev-parse","HEAD")
    assert git("rev-parse",REF)==commit
    cfg = json.loads(Path("configs/rebuild146.json").read_bytes())
    assert digest(DLL)==cfg["engine_sha256"]
    files = [ROOT.parent/p for p in SOURCES]
    assert [digest(f) for f in files]==list(SOURCES.values())
    folder = ROOT/f"release-{commit[:10]}"
    folder.mkdir(parents=True)
    stem = files[0]
    init = torch.load(stem,map_location="cpu",weights_only=True)["state"]["actor"]
    network = torch.load(files[1],map_location="cpu",weights_only=True)["state"]
    out = {"initial."+k:v.numpy() for k,v in init.items()}
    out.update({"flow."+k:v.numpy() for k,v in network.items() if k not in ("path","bw","seconds")})
    with np.load(files[2],allow_pickle=False) as f:
        out["readout"] = f["weights"]
    np.savez(folder/"transfer.npz",**out)
    assert digest(folder/"transfer.npz")==cfg["comparison_sha256"]
    shutil.copyfile(DLL,folder/"engine.dll")
    shutil.copyfile("research/REBUILD146/Remote146.ps1",folder/"Remote146.ps1")
    shutil.copyfile("research/REBUILD146/PROTOCOL.md",folder/"PROTOCOL.md")
    bundle = folder/"source.bundle"
    git("bundle","create",str(bundle),REF,"^"+BASE)
    git("bundle","verify",str(bundle))
    assert git("bundle","list-heads",str(bundle)).split()==[commit,REF]
    metadata = dict(commit=commit,base=BASE,bundle=digest(bundle),inputs=[
        dict(name=k,sha256=digest(folder/k)) for k in ("engine.dll","transfer.npz")])
    (folder/"release.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    target = ROOT/f"REBUILD146-Windows-{commit[:10]}.zip"
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as z:
        for file in sorted(folder.iterdir()):
            z.write(file,file.name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for file in folder.iterdir():
            assert sha256(z.read(file.name)).hexdigest()==digest(file)
    print(target, target.stat().st_size, digest(target))


if __name__=="__main__":
    pack()
