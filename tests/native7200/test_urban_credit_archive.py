from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_credit_archive as archive


def test_fixed_counts_do_not_isolate_a_replica_per_mutated_bit():
    a = np.eye(3,dtype=bool)
    b = np.roll(a,1,axis=1)
    c = np.roll(a,2,axis=1)
    dx, moves, stages = archive._contrast(a,b)
    assert moves==stages==3 and np.count_nonzero(dx)==6
    dy = archive._contrast(a,c)[0]
    shape = archive._geometry([dx, -dx, dy, dy-dx, np.zeros_like(dx)])
    assert shape['rank']==2 and shape['nullity']==7
    with pytest.raises(ValueError,match='counts'):
        archive._contrast(a,a|b)


def test_stats_collapse_reversal_but_keep_demand_separate():
    records = [dict(request_sha256=req,before_sha256=x,after_sha256=y,
                    moved=2 if x!=y else 0, changed_stages=2 if x!=y else 0,
                    reward_gain=0) for req,x,y in [('s','a','b'),('s','b','a'),
                                                   ('t','a','b'),('s','a','a')]]
    result = archive._stats(records)
    assert result['unique_nonzero']==2 and result['identical']==1
    assert result['multi_move']==3 and result['multi_fraction']==.75


def test_mixed_cohort_penalty_and_tamper_rejection():
    x = np.eye(28,32,dtype=bool)
    packed = np.packbits(x).tobytes().hex()
    info = dict(day_offset=23,key=17,abi_sha256='source',
                records=[dict(count=2,tail=False,sha256='main'), dict(count=1,tail=True)])
    row = dict(day=23,key=17,request_sha256='source', main_external_sha256='main',
               arrived=2,tail_requests=1,completed=1,timeouts=1,arm='x',gs=1,
               switch=0,changes=0,pending_target=0,holding=.2,reward_raw=-60.2,
               penalized_ms=6000.,completed_ms=500.,replicas=28,terminal_sha256='t',
               matrix_sha256=sha256(x).hexdigest())
    np.testing.assert_array_equal(archive._verified(row,row,packed,info),x)
    for failure in (dict(request_sha256='drift'), dict(holding=0), dict(matrix_sha256='drift')):
        bad = dict(row,**failure)
        with pytest.raises(ValueError):
            archive._verified(bad,bad,packed,info)
