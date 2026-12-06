"""Only D/T input adaptation; all decoding, rewards and update rules inherited."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from edge_d.placement import StructuredPlacementPolicy
from edge_joint.versioned_timing import VersionedTiming
from edge_joint.constrained_timing import Network


class PlannedPlacementPolicy(StructuredPlacementPolicy):
    plan_feature_dim=20
    def __init__(self):
        super().__init__()
        self.net[0]=nn.Linear(117,32)
        self.stage['encode']=nn.Linear(39,16)
    @staticmethod
    def features(env):
        base=StructuredPlacementPolicy.features(env)
        summary=torch.as_tensor(env.w.user_plan.summary(env.w.plan_period))
        return torch.cat((base,summary.expand(*base.shape[:2],20)),dim=-1)


class MarginalPlacementPolicy(PlannedPlacementPolicy):
    """The original 92 means plus one state-conditioned score-strength mean."""
    def __init__(self):
        super().__init__()
        # No extra RNG consumption during network initialization.
        with torch.random.fork_rng(devices=[]):
            self.strength = nn.Linear(117, 1)
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)

    def mean_from_features(self, base, live=None):
        original = super().mean_from_features(base, live)
        return torch.cat((original, self.strength(self.aggregate(base))))


class PlannedTiming(VersionedTiming):
    def __init__(self,network_seed,*args,**kw):
        super().__init__(network_seed,*args,**kw)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(network_seed);self.online=Network();self.online.encoder[0]=nn.Linear(74,32)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
    def state(self):
        z=super().state();z['input_contract']='EXP112:old53+plan20+h1';return z
    def restore(self,z):
        assert z['input_contract']=='EXP112:old53+plan20+h1'
        super().restore(z)
