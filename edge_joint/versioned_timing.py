"""EXP107 data provenance and optional version-matched uniform sampling.

The existing DDQN optimizer, target and reward functions are inherited unchanged.
"""
from copy import deepcopy
from dataclasses import dataclass,asdict
from collections import Counter
import numpy as np
from edge_joint.constrained_timing import Transition,fingerprint
from edge_joint.continuous_timing import ContinuousTiming


@dataclass
class VersionedTransition(Transition):
    ds_version: str = ''


@dataclass
class SystemTransition(VersionedTransition):
    released_severity: float = 0.


class IndexedRNG:
    def __init__(self,base,indices):self.base=base;self.indices=list(indices)
    @property
    def bit_generator(self):return self.base.bit_generator
    def integers(self,high,size=None):
        assert self.indices and max(self.indices)<high
        return np.asarray(self.indices)[self.base.integers(len(self.indices),size=size)]


class VersionedTiming(ContinuousTiming):
    def __init__(self,*args,sampling_mode='current_version',**kwargs):
        super().__init__(*args,**kwargs)
        assert sampling_mode in ('current_version','uniform')
        self.sampling_mode=sampling_mode;self.current_version='';self.versions={}

    def bind(self,descriptor):
        version=fingerprint(descriptor)
        if version in self.versions:assert self.versions[version]==descriptor
        self.versions[version]=deepcopy(descriptor);self.current_version=version
        return version

    def add(self,transitions):
        for t in transitions:
            assert isinstance(t,VersionedTransition) and t.ds_version==self.current_version and t.ds_version in self.versions
            i=self.replay.position;full=len(self.replay)==self.replay.capacity
            self.replay.add([t]);h=fingerprint(asdict(t))
            if full:self.content_hashes[i]=h;self.exposures[i]=0
            else:self.content_hashes.append(h);self.exposures.append(0)

    def eligible(self):
        return [i for i,t in enumerate(self.replay.data) if self.sampling_mode=='uniform' or t.ds_version==self.current_version]

    def update(self):
        ids=self.eligible();assert ids
        base=self.sampling.base if isinstance(self.sampling,IndexedRNG) else self.sampling
        self.sampling=IndexedRNG(base,ids)
        log=super().update()
        sampled=[self.replay.data[i] for i in log['indices']]
        assert self.sampling_mode=='uniform' or all(t.ds_version==self.current_version for t in sampled)
        log.update(sampling_mode=self.sampling_mode,ds_version=self.current_version,pool_size=len(self.replay),
            eligible_unique_transitions=len(ids),eligible_scenarios=len({self.replay.data[i].world for i in ids}),
            batch_unique_transitions=len(set(log['indices'])),batch_unique_scenarios=len({t.world for t in sampled}),
            sampled_versions=dict(Counter(t.ds_version for t in sampled)),sampling_with_replacement=True)
        return log

    def state(self):
        z=super().state();z['versioning']=dict(mode=self.sampling_mode,current=self.current_version,versions=deepcopy(self.versions))
        return z

    def restore(self,z):
        assert 'versioning' in z,'Legacy unversioned Replay must not be silently imported for training'
        mode=z['versioning']['mode'];assert mode==self.sampling_mode,'Sampling protocol mismatch'
        saved=deepcopy(z);saved['replay']=[{k:v for k,v in t.items() if k not in ('ds_version', 'released_severity')} for t in z['replay']]
        super().restore(saved)
        self.current_version=z['versioning']['current'];self.versions=deepcopy(z['versioning']['versions'])
        transition = SystemTransition if hasattr(self, 'system_credit') else VersionedTransition
        self.replay.data=[transition(**t) for t in z['replay']]
        assert all(t.ds_version in self.versions for t in self.replay.data)
        assert all(self.content_hashes[i]==fingerprint(asdict(t)) for i,t in enumerate(self.replay.data))


def zero_checks():
    scales=dict(C0=2.,P0=4.,A0=1.,bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167)
    a=VersionedTiming(7,8,9,'B',scales);v=a.bind({'D':'d1','S':'s1','execution':'e1'})
    def tr(world,version):return VersionedTransition([0.]*54,0,[0.]*54,False,2,167,1.,2.,3,0.,world,'factual',0.,0.,1,ds_version=version)
    a.add([tr('sceneA',v),tr('sceneB',v)])
    assert a.eligible()==[0,1]
    w=a.bind({'D':'d2','S':'s1','execution':'e1'});a.add([tr('sceneA',w)])
    assert a.eligible()==[2] and a.replay.data[0].ds_version==v
    s=a.state();b=VersionedTiming(7,8,9,'B',scales);b.restore(s);assert b.eligible()==[2]
    rng=IndexedRNG(np.random.default_rng(10),[0,1]);r=deepcopy(rng)
    assert np.array_equal(r.integers(3,64),rng.integers(3,64)) and r.bit_generator.state==rng.bit_generator.state
    # Uniform mode keeps the original index stream, not just the same distribution.
    old=np.random.default_rng(11);new=IndexedRNG(deepcopy(old),list(range(3)))
    assert np.array_equal(old.integers(3,size=64),new.integers(3,size=64))
    b.sampling_mode='uniform';assert b.eligible()==[0,1,2]
    assert a.utilities(a.replay.data)==[-1.]*3 and a.b==-2/167
    return dict(passed=True,physical_steps=0,gradient_steps=0,same_version_different_scenes_eligible=True,
                different_version_excluded=True,uniform_exact_index_stream=True,restore_and_raw_reward_unchanged=True)
