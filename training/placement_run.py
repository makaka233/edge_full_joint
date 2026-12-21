"""External caller and batch checkpoints for the placement-only policy."""
import json
from pathlib import Path

import torch

from agents.deployment.placement import PlacementAgent
from training.adaptive_run import Run, signature, quality
from training.agent_d_run import layout_digest, read_catalog, read_routes, save_json, sha, version

ROOT=Path("runs/results/REBUILD128")
CONFIG=Path("configs/agent_d128.json")
ORIGINS={12401:28,12402:48}


def read(p):
    return json.loads(p.read_bytes())


def software():
    result=signature()
    for name in ("agents/deployment/placement.py","training/placement_run.py"):
        result["sources"][name]=sha(Path(name))
    return result


def origin(model):
    step=ORIGINS[model]
    return ROOT.parent/"REBUILD126"/f"{model}-prior"/f"policy-{step:03d}.pt"


class Training:
    def __init__(self,sim,folder,cfg):
        if (set(cfg)!=set(read(CONFIG)) or not 0<cfg["value_lr"]<1
                or any(type(v) is not int or v<1 for k,v in cfg.items() if k!="value_lr")
                or cfg["horizon"]>168 or cfg["batch"]<2):
            raise ValueError("invalid training configuration")
        self.sim,self.folder,self.cfg=sim,folder,cfg
        self.agent=PlacementAgent(read_catalog(sim.dll),read_routes(sim.dll),cfg)
        self.step=0
        self.source=version()
        self.origin=None

    def initialize(self,model):
        path=origin(model)
        proof=Path("research/REBUILD126/EVIDENCE.md").read_text(encoding="utf8")
        if sha(path) not in proof:
            raise ValueError("unverified source model")
        source=Run.load(self.sim,path)
        self.agent.actor.import_generator(source.agent.actor)
        self.origin=dict(sha=sha(path),model=model,step=source.step)

    def save(self):
        path=self.folder/f"policy-{self.step:03d}.pt"
        tmp=path.with_suffix(".tmp")
        obj=dict(software=software(),source=self.source,origin=self.origin,
                 step=self.step,cfg=self.cfg,state=self.agent.save(),digest=layout_digest(self.agent.actor))
        torch.save(obj,tmp)
        tmp.replace(path)
        save_json(self.folder/"latest.json",dict(file=path.name,sha=sha(path)))

    @classmethod
    def load(cls,sim,path):
        data=torch.load(path,map_location="cpu",weights_only=True)
        if data["software"]!=software():
            raise ValueError("wrong software for checkpoint")
        run=cls(sim,path.parent,data["cfg"])
        run.agent.restore(data["state"])
        if layout_digest(run.agent.actor)!=data["digest"]:
            raise ValueError("wrong policy digest")
        run.source,run.origin,run.step=data["source"],data["origin"],data["step"]
        return run

    def sample(self):
        start=self.cfg["train_first"]+self.step*self.cfg["batch"]
        return self.sim.draw(self.agent,list(range(start,start+self.cfg["batch"])),stream=128)

    def update(self,batch):
        rows,paths,outcomes=batch
        stats=self.agent.learn(rows,paths,outcomes)
        self.step+=1
        result=dict(rows=rows,stats=stats,metrics=quality(rows))
        save_json(self.folder/f"train-{self.step:03d}.json",result)
        self.save()
        return result
