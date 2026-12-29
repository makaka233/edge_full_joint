"""Gumbel race with refinable endpoint bins, using independent binary digits."""
import math
import numpy as np

BITS=53
DELTA=2.**-BITS
TOP=1.-DELTA
LOG_UNIT=BITS*math.log(2.)

def _extreme(rng,left):
    # Expand the binary digits of U or (1-U) until the first nonzero word.
    # In an endpoint bin the relative error of -log(1-u) ~ u is < 2**-53.
    # Work in the logarithmic domain even for probabilities below exp(-745).
    k=1
    while True:
        r=float(rng.random())
        if r!=0.:break
        k+=1
    # One further independent word avoids another finite endpoint cutoff
    # on the significand of the first nonzero word.
    log_dist=math.log(r+float(rng.random())*DELTA)-k*LOG_UNIT
    return -log_dist if left else -math.log(-log_dist)

def race(rng,n):
    u=rng.random(n)
    endpoint=(u==0.)|(u==TOP)
    with np.errstate(divide='ignore'):
        g=-np.log(-np.log1p(-u))
    for j in np.flatnonzero(endpoint):
        g[j]=_extreme(rng,u[j]==0.)
    return g
