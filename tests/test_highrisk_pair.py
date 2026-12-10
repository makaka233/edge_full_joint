"""Risk is a physical outcome; uncertainty gates paired deployment benefit."""
import numpy as np
from edge_joint.physical_rebuild.highrisk_pair import windows,paired_credit
from research.SIM_V1_VALIDATION.run import world,deployment,tape_source
from edge_d.world import LoadAwareHeuristic
from edge_joint.adaptive_physics import footprint

def test_exogenous_stratification_is_disjoint_for_2_and_4_draws():
    for copies in (2,4):
        w=windows(0,17,copies)
        assert len(w)==6*copies
        for j in range(6):
            selected=[x for x in w if x['band']==j]
            assert len(selected)==copies
            for n,x in enumerate(selected):
                assert j*1200+48<x['start']<x['end']<(j+1)*1200
                for y in selected[:n]:
                    assert x['start']-48>=y['end']+1.5 or y['start']-48>=x['end']+1.5

def test_identical_layout_has_exact_zero_paired_physical_advantage():
    env=world(20261210,scaled=False)
    tape,_,_=tape_source(env,3.,7200.,'stable',20261251)
    mat=deployment(env,'A')
    hold=env.cost['holding_weight']*footprint(env,mat)
    o=paired_credit(env,mat,mat,
        LoadAwareHeuristic().scheduler(np.random.default_rng(17),0.),
        tape[0],period=0,seed=17,
        holding_incumbent=hold,holding_candidate=hold,precheck=False)
    assert abs(o['gain_reward_candidate_minus_incumbent'])<1e-12
    assert o['status']=='NO_RESOLVED_ADVANTAGE'
    assert not o['fast_policy_training_authorized']
