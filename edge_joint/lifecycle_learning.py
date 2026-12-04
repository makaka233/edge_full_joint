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


class PlannedTiming(VersionedTiming):
    def __init__(self,network_seed,*args,objective='normalized',**kw):
        super().__init__(network_seed,*args,**kw)
        if objective not in ('normalized','original_reward'):
            raise ValueError(f'Unknown timing objective: {objective}')
        self.objective=objective
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(network_seed);self.online=Network();self.online.encoder[0]=nn.Linear(74,32)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
    @property
    def b(self):
        return self.scales['bA'] if self.objective=='original_reward' else super().b

    def utilities(self,batch):
        if self.objective=='original_reward':
            return [-(t.cost+t.released_legacy_delay_cost)/self.scales['A0'] for t in batch]
        return super().utilities(batch)

    def state(self):
        z=super().state();z['input_contract']='EXP112:old53+plan20+h1'
        if self.objective!='normalized':z['objective']=self.objective
        return z
    def restore(self,z):
        assert z['input_contract']=='EXP112:old53+plan20+h1'
        if z.get('objective','normalized')!=self.objective:
            raise ValueError('Timing checkpoint objective mismatch')
        super().restore(z)
