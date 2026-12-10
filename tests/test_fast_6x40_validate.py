"""Test the experimental 6 x 40s protocol, not the approximate model's accuracy."""
import numpy as np
from research.FAST_6X40_VALIDATE.compare import windows, SAMPLES, WINDOW_SECONDS, STRATUM, TIMEOUT_SECONDS

def test_six_stratified_windows_nonoverlapping_and_reproducible():
    for period in (0,1):
        a=windows(period,20261210)
        b=windows(period,20261210)
        assert a==b and len(a)==SAMPLES==6
        for j,w in enumerate(a):
            assert w['period']==period and w['stratum']==j
            assert w['end']-w['start']==WINDOW_SECONDS==40
            assert period*7200+j*STRATUM < w['start'] < w['end'] < period*7200+(j+1)*STRATUM
            assert w['start']-(period*7200+j*STRATUM)>24

def test_independent_periods_and_preservation_of_two_hour_meaning():
    assert STRATUM==1200
    assert 6*40 == 240
    assert 240/7200==1/30
    assert windows(0,20261210)!=windows(1,20261210)
