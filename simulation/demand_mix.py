"""Optional ENV_DEMAND01 service mix for the existing 32-node physical environment."""
from hashlib import sha256

import numpy as np

from .demand import DAY, H, EvolvingDemand
from .native.inputs import ENVIRONMENT, SERVICES as S


def baseline():
    c = ENVIRONMENT['evolving']
    rates = (np.asarray(c['active_fraction'])*c['population_by_primary_service']
             * c['registered_fraction']*c['arrival_intensity_multiplier']/c['mean_interval_s'])
    pref = np.array(c['preference_alpha'])
    rates[c['personal_services']] = rates[0]*pref/pref.sum()
    return rates


BASE = baseline()
WORK = np.array([sum(S['work'][k] for k in chain) for chain in S['services']])
GROUPS = ([2,8,9],[3,4,6])
TRANSFER = 18.0


def targets(direction):
    result = BASE.copy()
    for g,sign in zip(GROUPS,(1.,-1.)):
        result[g] *= 1. + sign*direction*TRANSFER/(BASE[g]@WORK[g])
    if min(result)<=0 or not np.isclose(result@WORK,BASE@WORK):
        raise ValueError('invalid work allocation')
    return result


class MixDemand(EvolvingDemand):
    """Only replace the slowly varying intensity field. No placement or queue input."""
    def __init__(self,seed,*,first=None,rate_scale=1.,steps=168):
        super().__init__(seed,rate_scale=rate_scale,steps=steps)
        if first is None:
            first = 1 if seed%2 else -1
        if first not in (-1,1):
            raise ValueError('Expected +1 or -1 for the first mix')
        dwell = 2*H
        self.profile = 'mix'
        self.first,self.dwell = first,dwell
        self.identity = sha256(f'{self.identity}:ENV_DEMAND01:{first}:{dwell}:{TRANSFER}'.encode()).hexdigest()

    def _intensity(self,t):
        state = int(t//self.dwell)
        q = targets(self.first*(-1)**state)
        # Split each class target among active sources by existing user preference,
        # region and daily weights. A class with no active source stays silent.
        active = self.registered & self.on
        personal = active & self.personal
        device = active & ~self.personal
        weights = np.bincount((self.location[device]//8)*10+self.base[device],
                              minlength=40).reshape(4,10).astype(float)
        for area in range(4):
            weights[area,self.options] = self.pref[personal & (self.location//8==area)].sum(0)
        daily = 1+self.cfg['daily_amplitude']*np.sin(2*np.pi*t/DAY+self.daily)
        region = self.fields[0][3]
        local = self.fields[2][3]
        share = region*local
        denom = (weights*share*daily[:,None]).sum(0)*self.cfg['arrival_intensity_multiplier']
        factor = np.divide(q*self.intervals,denom,out=np.zeros(10),where=denom>0)
        return share*factor,(state+1)*self.dwell

    def decision_state(self):
        """Current source state in law, excluding future arrival buffers/RNG.

        Generation may run past clock. Undo only its periodic phase integration
        to clock; user/field values are those at the start of that same block.
        Poisson increments after clock are independent of observed increments.
        The scheduled refresh deadline is part of the observed source timer.
        """
        phase = self.phase.copy()
        rates = np.zeros((self.n,10))
        begin = self.clock
        if hasattr(self, 'observed_block'):
            begin, end, before, who, service, intensity = self.observed_block
            if not begin <= self.clock <= end:
                raise ValueError('Source observation outside generated block')
            rates[who,service] = intensity
            ids = np.flatnonzero(self.periodic)
            phase[ids] = (before[ids]+rates[ids].sum(1)*(self.clock-begin)) % 1.
        users = np.column_stack((self.uid,self.base,self.registered,self.on,
                                 self.home,self.away,self.location,phase,self.pref,rates))
        global_state = np.r_[self.clock,self.generated,getattr(self,'refresh',0.),
            getattr(self,'last_refresh',0.),self.first,self.dwell,self.daily,
            self.fields[0][3].ravel(),self.fields[2][3].ravel(),begin]
        assert users.shape==(self.n,21) and global_state.shape==(55,)
        return users,global_state

    def current_node_rates(self):
        """Derived current block intensity, with no RNG calls or future rows."""
        rates=np.zeros((32,10))
        if hasattr(self,'observed_block') and self.clock<self.observed_block[1]:
            _,_,_,who,service,intensity=self.observed_block
        else:
            factor,_=self._intensity(self.clock)  # Mix override is deterministic.
            factor*= (1+self.cfg['daily_amplitude']*np.sin(2*np.pi*self.clock/DAY+self.daily))[:,None]
            exposure=factor*self.rate_scale*self.cfg['arrival_intensity_multiplier']/self.intervals
            active=self.registered & self.on
            person=np.flatnonzero(active & self.personal);device=np.flatnonzero(active & ~self.personal)
            who=np.concatenate((device,np.repeat(person,len(self.options))))
            service=np.concatenate((self.base[device],np.tile(self.options,len(person))))
            intensity=exposure[self.location[who]//8,service].copy()
            intensity[len(device):]*=self.pref[person].ravel()
        np.add.at(rates,(self.location[who],service),intensity)
        return rates
