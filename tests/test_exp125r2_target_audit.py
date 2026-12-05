"""Small synthetic arithmetic fixtures; no simulator, replay fit or new GS."""
import math
import pytest
from scripts.exp125r2_target_audit import complete_returns,enrich_targets,error_summary,analyze


def fixture():
    rows=[dict(world='w',period=i,rho=-float(i),terminal=i==4) for i in range(1,5)]
    truth=complete_returns(rows,world_length=4,gamma=.5)
    audits=[];updates=[]
    for h,bootstrap in ((2,-9.),(4,0.)):
        updates.append(dict(world='w',period=h,metrics=dict(bootstrap=bootstrap)))
        carry=bootstrap;targets={}
        for i in range(h,0,-1):
            carry=-float(i)+.5*carry;targets[i]=carry
        for i in range(1,h+1):
            audits.append(dict(world='w',period=i,observed_through=h,prefix_steps=h-i+1,
                target=targets[i],previous_target=None if i>h-2 else 0.,
                loss_weight=1/h,raw_squared_error_coefficient_per_head=2/h))
    return rows,truth,audits,updates


def test_completed_factual_returns_reject_unfinished_or_false_terminal():
    rows,truth,_,_=fixture()
    assert truth[('w',4)]==-4 and truth[('w',3)]==-5
    with pytest.raises(ValueError):complete_returns(rows[:-1],world_length=4,gamma=.5)
    rows[0]['terminal']=True
    with pytest.raises(ValueError):complete_returns(rows,world_length=4,gamma=.5)


def test_target_error_is_exactly_discounted_frontier_bootstrap_error():
    _,truth,audits,updates=fixture()
    result,error=enrich_targets(audits,updates,truth,world_length=4,block_size=2,gamma=.5)
    assert error==0 and len(result)==6
    assert all(r['error']==0 for r in result if r['terminal_target'])
    assert [r['error'] for r in result[:2]]==[-1.,-2.]
    assert sum(r['fresh'] for r in result)==4
    audits[0]['target']+=1
    with pytest.raises(ValueError):enrich_targets(audits,updates,truth,world_length=4,block_size=2,gamma=.5)


def test_weighted_statistics_are_continuous_and_do_not_duplicate_samples():
    _,truth,audits,updates=fixture()
    rows,_=enrich_targets(audits,updates,truth,world_length=4,block_size=2,gamma=.5)
    s=error_summary(rows)
    assert s['count']==6 and s['unique_decision_records']==4
    assert s['MAE']==.5
    assert math.isclose(s['nominal']['weighted_MAE'],.75)
    assert math.isclose(s['nominal']['bootstrap_target_mass_fraction'],.5)
    assert math.isclose(s['raw_squared_error_coefficient']['weighted_MAE'],.75)
    assert not error_summary([])['verified']


def test_partial_real_panel_is_refused_without_reading_results(tmp_path):
    with pytest.raises(FileNotFoundError,match='All four paired replays'):
        analyze(tmp_path)
