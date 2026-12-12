"""No native simulation or checkpoint required."""
import pytest
from edge_joint.native7200.validation.analyze_stability import classify, signals, dist


def test_slow_threshold_uses_strict_inequality_and_keeps_maximum():
    rows=[dict(us=n,gs=i,label='13a') for i,n in enumerate((2.,2.,2.,3.,4.))]
    result=classify(rows)
    assert result['slow']==1 and result['limit']==3.
    assert result['us']['maximum']==4.
    assert [r['slow'] for r in rows]==[0,0,0,0,1]
    assert dist(range(1,21))['p95']==19


@pytest.mark.parametrize('kind,field',[
    ('period','sample_hash'),('traffic','sha256'),('chunk','dispatch'),('tail','timeouts')])
def test_pair_signals_ignore_host_jitter_but_not_simulation_changes(kind,field):
    row=dict(kind=kind,gs=1,until=300,active=2,heap=10,dispatch='a',network_calls=25,
             decisions=30,completed=2,timeouts=0,events=200,stale=2,nonfinal_count=20,
             final_count=10,requests=10,sha256='x',replay=100,samples=100,sample_hash='b')
    assert signals([row])==signals([dict(row,cpu=3,wall=4,core0=2,ws=8)])
    assert signals([row])!=signals([dict(row,**{field:None})])
