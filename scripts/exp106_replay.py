"""One optional factor: uniform Replay sampling within the current verified D/S version.

TD target, losses, optimizers, targets, counts and stored experiences are unchanged.
The independent EXP106 protocol maps the current case to the exact frozen D/S hash.
"""
import numpy as np


class VersionRNG:
    def __init__(self,base):self.base=base;self.eligible=[]
    @property
    def bit_generator(self):return self.base.bit_generator
    def select_version(self,replay,current_case):
        # Only this run was collected with DS2; inherited cases have verified older pairs.
        self.eligible=[i for i,t in enumerate(replay.data) if t.world==current_case]
        assert self.eligible
    def integers(self,high,size=None):
        assert self.eligible and max(self.eligible)<high
        return np.asarray(self.eligible)[self.base.integers(len(self.eligible),size=size)]


def arithmetic_check():
    from copy import deepcopy
    base=np.random.default_rng(106);wrapped=VersionRNG(deepcopy(base));wrapped.eligible=list(range(10))
    assert np.array_equal(base.integers(10,size=64),wrapped.integers(10,size=64))
    wrapped.eligible=[2,5,9];probe=deepcopy(wrapped)
    assert np.array_equal(probe.integers(10,size=64),wrapped.integers(10,size=64))
    assert probe.bit_generator.state==wrapped.bit_generator.state
    assert set(wrapped.integers(10,size=64))<=set([2,5,9])
    return dict(passed=True,gradient_steps=0,physical_steps=0,reward_or_optimizer_changed=False)
