import pytest

from edge_joint.native7200.validation.city_e_review import per_arm


def test_duration_ratio_not_average_of_gs_ratios():
    records,parts=[],[]
    for i in range(1,13):
        n,wire=(10,90) if i==1 else (90,10)
        records.append(dict(gs=i,arrived=n,timeouts=0,completed=n,penalized_ms=100,
                            holding=0,switch=0,reward_raw=-1,cpu_peak_util=0.4,wired_peak_util=0.3))
        parts.append(dict(gs=i,cpu=100-wire,access=0,wireless=0,inter=wire,penalty=0))
    totals=dict(per_period_ms=parts,gs=12,pending_target=0,arrived=1000,timeouts=0,
                penalized_ms=100,completed_ms=100,p99_completed_ms=100,reward=-12,holding=0,
                switch=0,total_cost=0,changes=0,end_active=0,tail_active=0,layout_sha256="example")
    day,windows=per_arm({"arm":"keep"},totals,records)
    assert day["share_pct"]==pytest.approx(10.8) and day["in_range"]
    assert day["windows_in_range"]==11 and windows[0]["share_pct"]==90
    parts[0]["inter"]=20
    with pytest.raises(ValueError,match="latency"):
        per_arm({},totals,records)
