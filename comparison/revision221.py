"""Predeclared joint supply/demand sensitivity, independent of measured latencies."""
import numpy as np


def revise(w,variant):
    if variant not in ('field','reference'):
        raise ValueError(variant)
    # Six per-user rate coefficients, IWQoS23 Shen et al. Table V.
    # Correlate catalogue size with rate while retaining within-size variation.
    z=(w.rate-.0095-.0001*(w.s-8))/.0005
    u=.5*(w.s-8)/12+.5*z
    w.rate=float(np.interp(u,np.linspace(0,1,6),[.0123,.0130,.0133,.0135,.0137,.0145]))
    # JetPack 6.2 tables 11-14 FP16 ViT-B/16. Preserve joint hardware ranks.
    w.rated=np.interp((w.rated-90)/102.5,np.linspace(0,1,8),
                      [62.4,98.,98.6,103.3,158.,158.6,190.2,192.5])
    w.variant=variant
    if variant=='reference':
        # The R family has an extra reference-verification workload. Use the
        # calibrated heavy-model cost centre, retaining its within-family spread.
        w.work[w.ref] *= 24.6/18
