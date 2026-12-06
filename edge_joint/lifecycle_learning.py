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


class ExecutionPlacementPolicy(PlannedPlacementPolicy):
    """Original 92-action actor with zero-initialized execution feedback inputs."""
    def __init__(self, original):
        super().__init__()
        self.load_state_dict(original.state_dict())
        self.global_feedback = nn.Linear(27, 32, bias=False)
        self.stage_feedback = nn.Linear(9, 16, bias=False)
        nn.init.zeros_(self.global_feedback.weight)
        nn.init.zeros_(self.stage_feedback.weight)

    def mean_from_features(self, base, live=None):
        if live is None:
            return super().mean_from_features(base)
        global_hidden = self.net[0](self.aggregate(base)) + self.global_feedback(self.aggregate(live))
        stage_hidden = torch.tanh(self.stage['encode'](base) + self.stage_feedback(live))
        stage = self.stage['head'](torch.cat((stage_hidden.mean(1), stage_hidden.amax(1)), dim=1))
        return torch.cat((self.net[2](self.net[1](global_hidden)), stage.flatten()))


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


class ExecutionTiming(PlannedTiming):
    """Actual cost and deadline releases, using the original DDQN update."""
    def utilities(self, batch):
        return [-(t.cost + t.released_legacy_delay_cost) / self.scales['A0'] for t in batch]

    def eligible(self):
        # The pilot never wraps its Replay ring. Keep at most two 8-GS windows.
        return list(range(max(0, len(self.replay) - 16), len(self.replay)))
