"""Pure workload transformations, independent of the simulator and its state."""
import math


def aggregate(stages, services):
    """P2 uses the chain's input/output and sums CPU work, RAM and SSD."""
    units = []
    for chain in services:
        if not len(chain) or any(k < 0 or k >= len(stages) for k in chain):
            raise ValueError("Invalid service chain")
        first, last = stages[chain[0]], stages[chain[-1]]
        units.append([sum(stages[k][j] for k in chain) if j in (0, 3, 4)
                      else first[1] if j == 1 else last[2] for j in range(5)])
    return units


def intermediate(stages, services, multiplier):
    """S7 scales the two matching sides of each internal transfer before aggregation."""
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Invalid transfer multiplier")
    out = [list(row) for row in stages]
    for chain in services:
        for a, b in zip(chain, chain[1:]):
            size = stages[a][2]
            if not math.isclose(size, stages[b][1], rel_tol=0., abs_tol=1e-8):
                raise ValueError("Original adjacent data volumes disagree")
            out[a][2] = out[b][1] = size * multiplier
    return out
