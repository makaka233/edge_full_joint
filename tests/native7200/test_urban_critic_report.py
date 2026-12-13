"""Public post-run checks. No physics or local weights are needed."""
import numpy as np
import pytest

from edge_joint.native7200.validation.urban_critic_report import bottleneck, pressure
from edge_joint.native7200.validation.urban_profile import city_profile
from edge_joint.native7200.validation.urban_v3_report import _rows
from edge_joint.native7200.validation.urban_v6 import ROOT
from edge_joint.native7200.validation.urban_v6_data import ARCHIVE


def test_capacity_includes_last_deadline():
    seconds = np.array([[.25,.25],[.5,1.]])
    stage,rate,ratio,miss = bottleneck(seconds,np.ones_like(seconds,dtype=bool),[0,1],21610)
    assert stage==1 and rate==3. and ratio==pytest.approx(21610/21600)
    assert miss==6


@pytest.mark.parametrize('folder,name,kind,size,severe',[
    (ARCHIVE,'train.csv','train',64,0),
    (ROOT/'run','observations.csv','test',24,19)])
def test_csv_and_window_join(folder,name,kind,size,severe):
    report=pressure(folder,_rows(folder/name),city_profile()['hardware'],kind)
    speech=[r for r in report if r['service']=='speech' and r['slot']==9]
    assert len(speech)==size
    assert sum(100*r['window_timeouts']>=r['window_arrived'] for r in speech)==severe
    if kind=='test':
        case,=[r for r in speech if r['arm']=='s17_b0' and r['demand']==20272004]
        assert case['stage']==16 and case['stage16_rate']==case['isolated_per_second']==10.75
        assert case['min_missed']==6468 and case['timeouts']==59413
    else:
        assert min(r['stage16_rate'] for r in report)==15.
