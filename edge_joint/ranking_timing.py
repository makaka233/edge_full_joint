"""One EXP109 training-only margin objective; inference and DDQN target unchanged."""
from copy import deepcopy
import torch
from edge_joint.versioned_timing import VersionedTiming


class RankingTiming(VersionedTiming):
    def __init__(self,*args,rank_weight=0.,pairs=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.rank_weight=float(rank_weight)
        self.rank_pairs=deepcopy(pairs or [])

    def auxiliary_objective(self):
        if not self.rank_pairs:
            return torch.zeros(()),dict(rank_loss=0.,rank_weight=self.rank_weight,rank_samples=0)
        x=torch.tensor([p['obs'] for p in self.rank_pairs],dtype=torch.float32)
        delta=torch.tensor([p['delta_utility'] for p in self.rank_pairs],dtype=torch.float32)
        q=self.online(x);gap=q[:,1]-q[:,0]
        # A finite eight-step preference, not a supervised target for full episode Q.
        rank=torch.relu(delta.abs()-delta.sign()*gap).mean()
        return self.rank_weight*rank,dict(rank_loss=float(rank.detach()),rank_weight=self.rank_weight,
            rank_samples=len(self.rank_pairs),rank_gap=gap.detach().tolist(),
            rank_agreement=float(((gap*delta)>0).float().mean()))

    def state(self):
        z=super().state()
        z['ranking']=dict(weight=self.rank_weight,pairs=deepcopy(self.rank_pairs))
        return z

    def restore(self,z):
        super().restore(z)
        if 'ranking' in z:
            self.rank_weight=z['ranking']['weight'];self.rank_pairs=deepcopy(z['ranking']['pairs'])
