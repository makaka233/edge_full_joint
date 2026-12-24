"""Official Agent-D. Bind one immutable physical catalog per environment."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from .policy165 import Policy
from .temporal167 import OrderedHistory, state


@dataclass(frozen=True, kw_only=True)
class Input(OrderedHistory):
    split: torch.Tensor      # node x (ready, reserved), log1p(seconds)
    risk_bins: torch.Tensor  # newest first, fraction high per 900 s
    catalog_id: str


class Decision(Policy):
    def __init__(self, lib, initial, model_seed, shared=None):
        if torch.get_default_dtype() != torch.float64:
            raise ValueError("construct frozen Agent-D under FP64")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model_seed)
            super().__init__(lib.Kernel(initial.tolist()), ordered=True)
            self.actor.physical168 = torch.nn.Linear(10,128,bias=False)
            torch.nn.init.xavier_uniform_(self.actor.physical168.weight)
        self.eval()
        spec = json.dumps(self.kernel.catalog(), sort_keys=True, allow_nan=False)
        self.catalog_id = hashlib.sha256(spec.encode()).hexdigest()
        if shared is not None:
            for name,p in shared.named_parameters():
                module,_,key = name.rpartition(".")
                setattr(self.get_submodule(module),key,p)

    def fingerprint(self):
        h = hashlib.sha256(b"Agent-D/168/ordered/FP64")
        for name,p in self.named_parameters():
            h.update(name.encode())
            h.update(p.detach().numpy().tobytes())
        return h.hexdigest()

    def history(self,cat,obs,n,b,prior,periods,seconds):
        h = state(cat,obs,n,b,prior,periods,self.actor.stage.dtype)
        split = np.log1p(obs[6848:6912].reshape(2,32).T)
        return Input(**vars(h),split=torch.tensor(split),catalog_id=self.catalog_id,
                     risk_bins=torch.tensor(seconds/900.))

    def encode(self,h):
        if not isinstance(h,Input) or self.catalog_id!=h.catalog_id:
            raise ValueError("history/catalog mismatch")
        return self.actor(h)

    def forward(self,h,*,action=None,seed=None):
        return self.score(self.encode(h),action=action,seed=seed)

    @torch.no_grad()
    def decide(self,h,seed):
        scores = self.encode(h)
        return self.score(scores,seed=seed),scores.forecast

    @torch.no_grad()
    def infer(self,h,seed):
        return self.decide(h,seed)[0].x
