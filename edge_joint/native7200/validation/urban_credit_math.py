"""Exact moments of a two-layout diagnostic, never a deployment selector."""
import math
import numpy as np

SIGMA = .5


def pdf(t):
    return math.exp(-.5*t*t)/math.sqrt(2*math.pi)


def moments(t, gain, centered_midpoint, tau, lam, c):
    """Trace of covariance after mapping a Gaussian score through the network."""
    if not (0 <= lam <= tau and tau > 0 and
            all(map(math.isfinite, (t, gain, centered_midpoint, tau, lam, c)))):
        raise ValueError('Invalid Jacobian geometry or contrast')
    a, k = centered_midpoint, gain/2
    m = gain*pdf(t)
    ss = SIGMA**2
    v_a = ((a*a+k*k+2*a*k*math.erf(t/math.sqrt(2)))*tau
           -4*a*k*t*pdf(t)*lam-m*m*lam)/ss
    var = (tau+lam)/ss
    cov = m*(tau+t*t*lam)/ss
    v_c = v_a + c*c*var - 2*c*cov
    if min(v_a,v_c) < -1e-10*max(1.,v_a):
        raise ArithmeticError('Invalid variance')
    return dict(variance_a=v_a, variance_c=v_c, covariance=cov, variance_d=var,
                true_norm_sq=m*m*lam/ss, proxy_only_bias_sq=(c-m)**2*lam/ss,
                oracle_c=cov/var, optimal_variance=v_a-cov**2/var, c=c)


def check():
    seed, n = 2026121304, 262144
    jac = np.array([[1., 2.],[-.4, .1],[.25,-1.7],[.5,.7]])
    w = np.array([.5,-.5,-.5,.5])
    axis = w@jac
    eps = np.random.default_rng(seed).standard_normal((n,len(w)))
    x = eps@w
    t, gain, baseline = .65, 1.7, -.52
    mid = -.35-baseline
    m = gain*pdf(t)
    truth = m*axis/SIGMA
    score = eps@jac/SIGMA
    raw = (mid+.5*gain*np.sign(x+t))[:,None]*score
    control = x[:,None]*score-axis/SIGMA
    results = {}
    for name, c in [('raw',0.), ('aligned',m), ('opposite',-m)]:
        theory = moments(t,gain,mid,float((jac**2).sum()),float(axis@axis),c)
        estimate = raw-c*control
        se = estimate.std(0,ddof=1)/math.sqrt(n)
        norm = (estimate**2).sum(1)
        norm_se = float(norm.std(ddof=1)/math.sqrt(n))
        second = theory['variance_c'] + theory['true_norm_sq']
        if (np.any(abs(estimate.mean(0)-truth)>6*se)
                or abs(norm.mean()-second)>6*norm_se):
            raise AssertionError('Control first or second moment check failed')
        results[name] = dict(**theory, mean=estimate.mean(0).tolist(), mean_se=se.tolist(),
                             second_mc=float(norm.mean()), second_exact=second, second_se=norm_se)
    return dict(seed=seed, n=n, t=t, gain=gain, centered_midpoint=mid, baseline=baseline,
                jacobian=jac.tolist(), direction=w.tolist(), exact=truth.tolist(), cases=results)
