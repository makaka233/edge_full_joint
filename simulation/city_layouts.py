"""Physical probes only. Every arm shares all 29 ordinary servers."""
import numpy as np

from .native.inputs import SERVICES
from .reward import legal

CHAINS = SERVICES["services"]

# The same complete-chain fallback is available before and after each change.
# Where the first tuple is a node, the second tuple contains service IDs.
GENERAL = {
    1:(2,6,8), 4:(2,8,0), 5:(2,5,7),
    9:(1,9,5), 11:(1,9,2), 12:(1,9,4), 13:(1,5,8),
    16:(0,2,8), 17:(0,5,9), 20:(1,8,6), 21:(2,3,5),
    25:(6,4,1), 28:(6,4,9), 29:(6,0,3),
    2:(2,), 3:(8,), 6:(5,), 7:(2,), 10:(1,), 14:(9,), 15:(1,),
    18:(0,), 19:(3,7), 22:(8,), 23:(5,), 26:(6,), 27:(4,7), 30:(6,), 31:(3,7)
}
# Keyed by fast site. Stage IDs, not service IDs. Capacity is checked below.
# Mixed prioritizes the three largest all-day inference workloads on the design
# day. Serve OCR end-to-end on C whenever selected. Small stages use spare space.
FAST = {
    "whole_mixed": {0: (*CHAINS[3], *CHAINS[7]), 8: CHAINS[9], 24: (*CHAINS[4], *CHAINS[7])},
    "split_home": {0: (7,21,23), 8: (25,9), 24: (16,15,22)},
    "split_office": {0: (26,27), 8: (4,21,23), 24: (19,9)},
    "split_mixed": {0: (7,21,23), 8: (4,22), 24: (26,27)},
}


def layouts():
    base = np.zeros((28, 32), bool)
    for host, services in GENERAL.items():
        for service in services:
            base[CHAINS[service], host] = True
    out = {}
    for name, fast in FAST.items():
        x = base.copy()
        for node, stages in fast.items():
            x[list(stages), node] = True
        if not legal(x):
            raise ValueError(f'Infeasible city layout: {name}')
        out[name] = x
    return out
