"""P4 a-priori error envelopes for UNOBSERVED request outcomes.

These are *worst-case deterministic* bounds conditional on exact known results,
service deadlines and a complete external arrival tape.  If bounds are too
wide the gate does NOT output training reward; it requires full simulation.
They are not bootstrap confidence intervals and do not invent queue states.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil,floor,isfinite


@dataclass(frozen=True)
class ErrorBudget:
    mean_seconds: float = .020
    p99_seconds: float = .100
    failure_fraction: float = .02
    reward: float = .20


def _interpolated_quantile(values,q=.99):
    arr=sorted(values)
    if not arr:return None
    h=(len(arr)-1)*q
    a=int(floor(h));b=int(ceil(h))
    return arr[a]*(b-h)+arr[b]*(h-a) if a!=b else arr[a]


def certified_outcome_interval(services,known,*,deadline_by_service,
                               failure_penalty_seconds,delay_weight,
                               holding_cost,switch_cost,budget=ErrorBudget(),
                               physical_start_state_certified=False,
                               complete_external_tape=False,
                               known_outcomes_verified=False):
    """One outcome per registered external arrival.

    ``services`` maps stable request IDs to service ID for *every* arrival;
    ``known`` maps a subset of those IDs to (penalized_delay, was_timeout).
    Without authenticated physical states, sampled outcomes are not known.
    """
    if not (physical_start_state_certified and complete_external_tape and known_outcomes_verified):
        return dict(status='FULL_REQUIRED',reason='No verified actual physical state/tape/outcomes')
    if not set(known).issubset(services):raise ValueError('Unknown request in observed subset')
    if not all(isfinite(float(x)) and x>=0 for x in (failure_penalty_seconds,delay_weight,holding_cost,switch_cost)):
        raise ValueError('Invalid score coefficients')
    count=len(services)
    lo=[];hi=[];nfail=0
    for rid,svc in services.items():
        theta=float(deadline_by_service[svc])
        if not isfinite(theta) or theta<=0:raise ValueError('Invalid request-specific deadline')
        if rid in known:
            delay,is_fail=known[rid]
            delay=float(delay)
            if not isfinite(delay) or delay<0 or delay>theta+failure_penalty_seconds+1e-8:
                raise ValueError('Invalid physical observed penalized delay')
            if bool(is_fail) and abs(delay-(theta+failure_penalty_seconds))>1e-7:
                raise ValueError('Timeout value inconsistent with declared deadline')
            lo.append(delay);hi.append(delay);nfail+=bool(is_fail)
        else:
            # Every outcome lies between 0 and deadline+timeout penalty.
            # A service-specific uncontended path lower bound may tighten this,
            # but zero is conservative for every admissible configuration.
            lo.append(0.);hi.append(theta+failure_penalty_seconds)
    unknown=count-len(known)
    if not count:
        lower=upper=0.;p99lo=p99hi=None;failurelo=failurehi=0.
    else:
        lower=sum(lo)/count;upper=sum(hi)/count
        p99lo=_interpolated_quantile(lo);p99hi=_interpolated_quantile(hi)
        failurelo=nfail/count;failurehi=(nfail+unknown)/count
    rewardlo=-(delay_weight*upper+holding_cost+switch_cost)
    rewardhi=-(delay_weight*lower+holding_cost+switch_cost)
    rw_width=rewardhi-rewardlo
    p99_width=0. if p99lo is None else p99hi-p99lo
    allowed=(upper-lower<=2*budget.mean_seconds
             and p99_width<=2*budget.p99_seconds
             and failurehi-failurelo<=2*budget.failure_fraction
             and rw_width<=2*budget.reward)
    # No full physical next-state certificate is supplied here: even a tight
    # statistical error envelope never authorizes a *new successor state*.
    return dict(status='STATISTICS_BOUNDED_STATE_UNKNOWN' if allowed else 'FULL_REQUIRED',
                request_count=count,exact_known_count=len(known),unknown_count=unknown,
                delay_interval_seconds=[float(lower),float(upper)],
                p99_interval_seconds=None if p99lo is None else [float(p99lo),float(p99hi)],
                failure_fraction_interval=[float(failurelo),float(failurehi)],
                reward_interval=[float(rewardlo),float(rewardhi)],
                max_midpoint_delay_error_seconds=float((upper-lower)/2),
                max_midpoint_p99_error_seconds=float(p99_width/2),
                max_midpoint_failure_error_fraction=float((failurehi-failurelo)/2),
                max_midpoint_reward_error=float(rw_width/2),
                reward_training_authorized=False,
                successor_state_authorized=False,
                reason='Exact future physical state still required; tight statistical intervals alone do not reconstruct queues')
