"""Small, fixed physical test fixtures. No on-line optimization or learned actions."""
import numpy as np

from .native.inputs import SERVICES
from .reward import legal

CHAINS = SERVICES["services"]
# B sites store entire large services or stage groups. C sites prioritize CPU.
# Each entry denotes a service at hosts in the corresponding column.
BALANCED = (1, 5, 9, 12, 13, 17, 21, 25, 28, 29)
COMPUTE = (0, 4, 8, 11, 16, 20, 24)
# Off-hours, working hours, and all-day compromise, fixed before replay.
WHOLE = {
    'home':   ([2,2,1,1,2,0,0,6,6,2], [8,5,9,9,8,5,4]),
    'office': ([2,2,1,1,1,0,2,6,6,0], [8,5,9,9,8,5,4]),
    'mixed':  ([2,2,1,1,2,0,1,6,6,0], [8,5,9,9,8,5,4]),
}
# C and B entries are the dominant inference/model stages only.
SPLIT = {
    'home':   ([2,8,1,9,1,0,2,6,6,4], [2,8,9,5,2,5,0]),
    'office': ([2,8,1,9,1,0,2,6,6,4], [2,8,1,9,1,4,6]),
    'mixed':  ([2,8,1,9,1,0,2,6,6,4], [2,8,1,9,2,5,6]),
}


def layouts():
    out = {}
    for name, (b, c) in WHOLE.items():
        x = np.zeros((28, 32), bool)
        for service, host in zip(b + c, BALANCED + COMPUTE):
            x[CHAINS[service], host] = True
        for service, hosts in {3:[2,10,18,26,1,9,17], 4:[6,14,22,30,25,28],
                               7:[3,7,15,19,23,27,31,8,5,12,21]}.items():
            x[np.ix_(CHAINS[service], hosts)] = True
        out['whole_' + name] = x
    for name, (b, c) in SPLIT.items():
        x = np.zeros((28, 32), bool)
        for s, host in zip(b + c, BALANCED + COMPUTE):
            x[CHAINS[s][1], host] = True
        # Local inputs and results can share a server with inference. All eligible
        # destinations stay available to the same frozen scheduler.
        for k, hosts in {
            0:[17,18,25], 2:[17,29,20],
            3:[9,12,13,10,8], 5:[9,13,21],
            6:[1,5,12,21], 8:[1,12,21],
            9:[2,10,18,26,9], 10:[11,17,28], 11:[2,10,18,26,0],
            12:[12,25,28,24], 14:[8,25,28,24],
            15:[1,5,9,28,6], 16:[5,17,29], 17:[1,12,29,16],
            18:[25,28,29], 20:[25,28],
            21:[3,15,19,31,0], 22:[3,15,19,31,0], 23:[3,15,19,31,0],
            24:[1,5,13,6,4], 26:[9,12,13,29,11],
        }.items():
            x[k, hosts] = True
        out['split_' + name] = x
    for label, x in out.items():
        if not legal(x):
            raise ValueError(f'Infeasible physical fixture: {label}')
    return out
