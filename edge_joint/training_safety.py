"""User-authorized EXP112 T training safety window; no change to learning."""
import math

WINDOW=16

def persistent_failure(rows):
    settled=[r for r in rows if 'reward_raw' in r]
    if any(not math.isfinite(r['reward_raw']) for r in settled):return 'nonfinite_reward'
    for i in range(WINDOW-1,len(settled)):
        group=settled[i-WINDOW+1:i+1]
        severe=all(r['reward_raw']<=-20 for r in group)
        large=all(r['censored']>=10 and r['censored']/max(1,r['requests'])>=.01 for r in group)
        if (severe or large) and group[-1]['backlog_out']>group[0]['backlog_out']:
            return 'sixteen_consecutive_severe_or_large_censor_with_growing_backlog'
    return None

def checks():
    from copy import deepcopy
    bad=[dict(period=i+1,reward_raw=-25.,requests=100,censored=0,backlog_out=i) for i in range(16)]
    assert persistent_failure(bad[:3]) is None and persistent_failure(bad[:15]) is None
    assert persistent_failure(bad)
    low=deepcopy(bad)
    for r in low:r.update(reward_raw=-1.,censored=10)
    assert persistent_failure(low)
    recovered=deepcopy(bad);recovered[8]['reward_raw']=-1
    assert persistent_failure(recovered) is None
    nongrowing=deepcopy(bad)
    for r in nongrowing:r['backlog_out']=5
    assert persistent_failure(nongrowing) is None
    assert persistent_failure([dict(reward_raw=float('nan'))])=='nonfinite_reward'
    assert persistent_failure([*bad[:15],dict(period=16)]) is None
    return dict(passed=True,window=WINDOW,three_steps_no_stop=True,sixteen_still_stop=True,
                censor_rule_retained=True,recovery_breaks_streak=True,nonfinite_immediate=True,
                unsettled_row_excluded=True,new_physical_gs=0,new_gradients=0)
