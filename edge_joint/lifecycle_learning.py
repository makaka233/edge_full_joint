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
    def __init__(self,network_seed,*args,**kw):
        super().__init__(network_seed,*args,**kw)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(network_seed);self.online=Network();self.online.encoder[0]=nn.Linear(74,32)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=3e-4)
    def state(self):
        z=super().state()
        z['input_contract']='EXP112:old53+plan20+h1'
        if hasattr(self, 'system_credit'):
            z['system_credit'] = dict(self.system_credit)
        if hasattr(self, 'paired_fit_history'):
            z['paired_fit_history'] = deepcopy(self.paired_fit_history)
        return z
    def restore(self,z):
        assert z['input_contract']=='EXP112:old53+plan20+h1'
        if 'system_credit' in z:
            from .system_timing import BOUNDED_QUEUE, configure_system_timing
            spec = z['system_credit']
            # A generic learner can be created before the checkpoint's training
            # scales are known. Shape the policy with the saved calibration.
            self.scales = deepcopy(z['meta']['scales'])
            bounded = spec.get('queue_transform') == BOUNDED_QUEUE
            configure_system_timing(self, spec['mode'], spec['delay_weight'], restoring=True, bounded_queue=bounded)
            if 'paired_layout_scales' in z['online']:
                from .paired_layout_timing import enable
                for network, name in ((self.online, 'online'), (self.target, 'target')):
                    enable(network, z[name]['paired_layout_scales'])
            elif hasattr(self.online, 'paired_layout_scales'):
                for network in (self.online, self.target):
                    delattr(network, 'paired_layout_scales')
            if self.system_credit != spec:
                raise ValueError('Changed timing utility configuration in restored checkpoint')
        elif hasattr(self, 'system_credit'):
            raise ValueError('Cannot load a legacy architecture into a system timing learner')
        super().restore(z)
        if 'paired_fit_history' in z or hasattr(self, 'paired_fit_history'):
            from .online_timing_calibration import restore_history
            restore_history(self, z)
