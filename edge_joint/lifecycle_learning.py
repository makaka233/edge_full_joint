"""D/T policy adaptations for lifecycle inputs and optional timing value priors."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from edge_d.placement import StructuredPlacementPolicy
from edge_joint.versioned_timing import VersionedTiming
from edge_joint.constrained_timing import Network

TIMING_KEEP_PRESSURE_INDEX = 15
TIMING_REDEPLOY_PRESSURE_INDEX = 19
TIMING_PRESSURE_PRIOR_WEIGHT = 1.0


class PressureTimingNetwork(Network):
    def forward(self, x):
        # compact48 reports log1p(maximum stage demand / eligible CPU).
        pressure_keep = torch.expm1(x[..., TIMING_KEEP_PRESSURE_INDEX])
        pressure_redeploy = torch.expm1(x[..., TIMING_REDEPLOY_PRESSURE_INDEX])
        overload_gain = (pressure_keep - 1).relu() - (pressure_redeploy - 1).relu()
        half_advantage = (TIMING_PRESSURE_PRIOR_WEIGHT / 2) * overload_gain
        return super().forward(x) + torch.stack((-half_advantage, half_advantage), dim=-1)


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
    def __init__(self,network_seed,*args,objective='normalized',prior='none',**kw):
        super().__init__(network_seed,*args,**kw)
        if objective not in ('normalized','original_reward'):
            raise ValueError(f'Unknown timing objective: {objective}')
        if prior not in ('none','pressure'):
            raise ValueError(f'Unknown timing prior: {prior}')
        self.objective=objective
        self.prior=prior
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(network_seed)
            self.online=PressureTimingNetwork() if prior=='pressure' else Network()
            self.online.encoder[0]=nn.Linear(74,32)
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
        if self.prior!='none':z['prior']=self.prior
        return z
    def restore(self,z):
        assert z['input_contract']=='EXP112:old53+plan20+h1'
        if z.get('objective','normalized')!=self.objective:
            raise ValueError('Timing checkpoint objective mismatch')
        if z.get('prior','none')!=self.prior:
            raise ValueError('Timing checkpoint prior mismatch')
        super().restore(z)
