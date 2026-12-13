"""Fixed physical probes. No learned placement or timing decisions."""
import numpy as np

from .native.inputs import CITY_PROFILE, REGIONAL_PROFILES, SERVICES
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
# The mixed layout keeps video, search and AR on C across both shifts.
# Full AR, speech and OCR now fit on C, including in the whole-chain control.
FAST = {
    "whole_mixed": {0: CHAINS[8], 8: CHAINS[9], 24: CHAINS[5]},
    # Duplicate AR near homes and OCR near offices. Keep the same complete
    # fallback at the 29 other nodes, including for all displaced services.
    "whole_home": {0: CHAINS[8], 8: CHAINS[8], 24: CHAINS[5]},
    "whole_office": {0: CHAINS[9], 8: CHAINS[9], 24: (*CHAINS[4], *CHAINS[7])},
    "split_home": {0: (7,21,22,23), 8: CHAINS[8], 24: CHAINS[5]},
    "split_office": {0: CHAINS[9], 8: (4,21,22,23), 24: (19,9,11)},
    "split_mixed": {0: (7,21,22,23), 8: (4,21,22,23), 24: CHAINS[8]},
}


def regional_layouts(day):
    """Four identical site tiers. The day type determines the destination, never the trace."""
    # B stations keep complete fallback chains. The local E stations can
    # hold small entire chains or front ends but not a large inference model.
    anchors = {
        1:(2,9), 4:(5,8), 5:(1,7),
        9:(2,9), 12:(1,7), 13:(5,8),
        17:(2,9), 20:(0,4), 21:(1,7),
        25:(4,6), 28:(0,9), 29:(2,4),
    }
    for region in (0,8,16,24):
        anchors[region+2] = (3,)
        anchors[region+3] = (7,)
    base = np.zeros((28,32), bool)
    for node, services in anchors.items():
        for s in services:
            base[CHAINS[s],node] = True

    # Keep the video gateway near the mobile population. Search, video and
    # LiDAR cannot run whole on C. Put the first two stages together if they fit.
    video, search, lidar = (6,7), (3,4), (19,9,11)
    speech, ar, ocr = (CHAINS[i] for i in (5,8,9))
    weekend = day % 7 >= 5
    fast = {
        'split_home': (video, ar, ocr, speech),
        'split_office': (search, ar, video, speech) if weekend else (ocr, video, search, lidar),
        'split_mixed': (video, search, ar, speech),
        'whole_home': (ar, ocr, ar, speech),
        'whole_office': (speech, ocr, ar, speech) if weekend else
                        (ar, ocr, speech, (*CHAINS[4], *CHAINS[7])),
        'whole_mixed': (speech, ocr, ar, (*CHAINS[4], *CHAINS[7])),
    }
    out = {}
    for name, groups in fast.items():
        x = base.copy()
        for region, stages in zip((0,8,16,24), groups):
            x[list(stages),region] = True
            if name.startswith('whole_'):
                x[CHAINS[3],region+6] = True
                x[CHAINS[7],region+7] = True
            else:
                x[[3,6],region+6] = True
                x[[18],region+7] = True
        if not legal(x):
            raise ValueError(f'Infeasible regional layout: {name}')
        out[name] = x
    return out


def downstream_swap(home):
    """Exchange just the equal-size video and AR inference replicas on C0/C8."""
    x = home.copy()
    if not (x[7,0] and x[25,8] and not x[7,8] and not x[25,0]):
        raise ValueError('Expected regional home inference hosts')
    x[np.ix_([7,25],[0,8])] = home[np.ix_([25,7],[0,8])]
    for key in ('ram_stage', 'ssd_stage'):
        cost = np.asarray(SERVICES[key])
        if not np.array_equal(home.T @ cost, x.T @ cost):
            raise ValueError('Swap changed per-node storage')
    if not legal(x) or not np.array_equal(home.sum(1), x.sum(1)):
        raise ValueError('Invalid downstream exchange')
    return x


def layouts(start_day=0):
    if CITY_PROFILE in REGIONAL_PROFILES:
        return regional_layouts(start_day)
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
