"""Make native D's 28x32x39 features from a completed slow-period demand state.

The lifecycle summary must be the REAL registered UserPlan forecast. Never
insert a fabricated 20-dimensional forecast or claim a fast T 74-vector from
unverified stage-level physical measurements.
"""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np

class FastStateNotAdmitted(RuntimeError): pass

class _WorldView:
    def __init__(self,original,observed,plan):
        self.original=original
        self.observed=observed.copy()
        self.user_plan=plan
        self.plan_period=int(original.plan_period)
    def __getattr__(self,name):
        return getattr(self.original,name)
    def node_demand(self):
        return self.observed.copy()


class _EnvView:
    def __init__(self,env,original_world,old):
        self._env=env
        self.w=original_world
        self.old=old.copy()
    def __getattr__(self,name):
        return getattr(self._env,name)


def d_observation_from_closed_macro(env,macro,*,current_layout):
    """Return native D cell features; no mutations of original demand model.

    Accept ONLY the REAL lifecycle plan.  This is an observation bridge, not a
    source of D policy-gradient credit or proof of macro state optimality.
    """
    if macro.get('schema')!='FAST_MACRO_STATE_V1':
        raise FastStateNotAdmitted('Unrecognized macro-state provenance')
    if int(macro['period'])<0 or macro['end_seconds']!=(macro['period']+1)*7200.:
        raise FastStateNotAdmitted('Non-consecutive or malformed time index')
    if macro['queue']['status']=='FULL_REQUIRED':
        raise FastStateNotAdmitted('Unreliable queue predecessor')
    w=env.w
    if not hasattr(w,'user_plan') or not hasattr(w,'plan_period'):
        raise FastStateNotAdmitted('Registered 20-dimensional lifecycle forecast is required')
    arr=np.asarray(macro['demand']['node_service_rate'],dtype=float)
    if arr.shape!=(env.N,len(env.c.services)) or not np.isfinite(arr).all() or np.any(arr<0):
        raise FastStateNotAdmitted('Invalid node-by-service demand shape')
    realplan=np.asarray(w.user_plan.summary(w.plan_period),dtype=float)
    if realplan.shape!=(20,) or not np.isfinite(realplan).all():
        raise FastStateNotAdmitted('Missing real lifecycle forecast')
    old=np.asarray(current_layout,dtype=bool)
    if old.shape!=(env.K,env.N) or not old.any(axis=1).all():
        raise FastStateNotAdmitted('Malformed executed deployment')
    from research.D_LEARNED.policy import DirectMatrixPolicy
    d=DirectMatrixPolicy.features(_EnvView(env,_WorldView(w,arr,w.user_plan),old))
    if tuple(d.shape)!=(28,32,39):
        raise RuntimeError('Native D observation contract must remain 28x32x39')
    if not np.isfinite(d.detach().cpu().numpy()).all():
        raise FloatingPointError('Nonfinite slow-period D observation')
    return dict(kind='NATIVE_D_FEATURES_FROM_OBSERVED_MACRO_DEMAND',
        feature_tensor=d,
        lifecycle_source='REAL_USER_PLAN',
        demand_source='CLOSED_PREVIOUS_PHYSICAL_MACRO',
        t_native_observation_available=False,
        t_native_missing='P9 native T requires 48 physical placement features, 3 physical cohort stats, lifecycle20 and 168 horizon; approximate macro missing certifiable per-stage physical measurements',
        d_t_training_authorized=False)


def verify_t_native_not_fabricated():
    """Explicitly reject an unproved 74-d native T observation."""
    raise FastStateNotAdmitted(
        'Cannot construct P9 native T74 from approximate macro resource summaries. '
        'Do not pad missing queue and cohort features or use estimated Reward as P8 exact credit.'
    )
