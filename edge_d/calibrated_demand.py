"""Opt-in EXP093 workload and macro process; historical worlds are unchanged."""
from copy import deepcopy
import numpy as np
from edge_d.long_demand import LongDemandWorld
from edge_d.world import make_world, stable_seed
from comparison.monolithic_service.environment import configure_workload


class CalibratedDemandWorld(LongDemandWorld):
    def _reveal_long(self):
        # Diagnostic schedule is registered ex ante, never a policy input.
        if hasattr(self, 'diagnostic_schedule'):
            s = self.diagnostic_schedule
            age = self.macro_index - self.diagnostic_start_index
            changed = age >= s['prefix_slots'] and s['family'] != 'stable'
            if s['family'] == 'transient':
                changed = changed and age < s['prefix_slots'] + s['transient_slots']
            self.hot_region, self.hot_service = s['changed_center'] if changed else s['initial_center']
            self.regime_id = s['global_regime']
        super()._reveal_long()
        # Split global traffic volume from spatial/service mix. Retain real
        # service composition effects on offered CU/s (logged, not normalized out).
        target = self.c.users * self.c.user_rate * self.scale
        self.scale *= target / self.rates(0).sum()
        self.log_global = float(np.log(self.scale))


def make_calibrated_world(population, scene, split, *, spec, candidate, profile, diagnostic=None):
    profile = deepcopy(profile)
    profile['compute_multiplier'] *= candidate['compute_scale_from_exp081']
    env = make_world(population, scene, split, configure=lambda c: configure_workload(c, profile),
                     demand_overrides=spec['demand_overrides'])
    # Same unchanged finish_pf regularizer as the comparison runtime.
    from edge_d._engine.edge_rl.config import Config
    from edge_d.world import CONFIG_DIR
    original = Config.load(CONFIG_DIR/'world.json')
    env.reference_work = float(np.asarray(original.stages)[:, 0].min())
    env.service_stages = tuple(tuple(c) for c in env.c.services)
    env.service_work = np.array([sum(env.c.stages[k][0] for k in c) for c in env.c.services])
    env.w = CalibratedDemandWorld(env.w, spec['long_demand'],
                                 stable_seed('EXP093-v1', population, scene, split, 'macro'))
    if diagnostic is not None:
        env.w.diagnostic_schedule = deepcopy(diagnostic)
        env.w.diagnostic_start_index = env.w.macro_index
        env.w._reveal_long()
    return env
