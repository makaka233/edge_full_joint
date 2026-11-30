"""Additive request-delay reward; no changes to simulator cost or stage reward."""
import math

def request_reward(penalized_sum,cost,n_ref):
    if not math.isfinite(n_ref) or n_ref<=0:raise ValueError('N_ref must be finite positive requests per step')
    return -(10.*float(penalized_sum)/n_ref+float(cost))

def released_reward(cost,cohorts,n_ref,now):
    # Cohort scores must already be available under their ORIGINAL absolute deadline.
    for row in cohorts:
        if row['score_deadline']>now+1e-8:raise ValueError('Unsettled future cohort cannot enter training reward')
        if len(row['penalized_delays'])!=row['requests']:raise ValueError('Cohort numerator/denominator mismatch')
    value=sum(sum(row['penalized_delays']) for row in cohorts)
    return request_reward(value,cost,n_ref),float(value),sum(row['requests'] for row in cohorts)
