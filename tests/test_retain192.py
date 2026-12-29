from training.retain192 import trial


def synthetic():
    return [[dict(requests=i,total=i*t,delay=t,backlog=7,elapsed_physical=86402.,
                  costs=[[.125*i*t,0.,0.,0.],[.875*i*t,0.,0.,0.]])
             for t in (8,6,5,4)] for i in range(1,49)]


def test_saving():
    rows=trial(synthetic())
    assert rows['actor'] and rows['better']
    assert rows['actor_saving']==2.5
    assert rows['physics_saving']==1.5
    assert rows['change_in_actor_saving']==-1


def test_failure_counts_even_when_average_falls():
    rows=synthetic()
    rows[4][-1].update(backlog=11001)
    t=trial(rows)
    assert not t['actor'] and not t['better']
    assert t['comparison']['all']['both']['material']
    assert t['comparison']['all']['all']['total']['new_hot']==1


def test_no_stable_subset():
    rows=synthetic()
    for group in rows:
        for state in group:
            state['backlog']=16000
    t=trial(rows)
    assert not t['better']
    assert t['comparison']['all']['both']['total']['systems']==0
