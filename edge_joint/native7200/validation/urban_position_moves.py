"""Offline position diagnostics. No model scores, CPU preferences or policy calls."""
import numpy as np


def _returns(items, need, room):
    """Enumerate inclusion-minimal releases that fit the source after removal."""
    low_r, low_s = need
    high_r, high_s = room

    def visit(start, ram, ssd, selected):
        if ram >= low_r and ssd >= low_s:
            # With nonnegative footprints no strict superset can be minimal.
            # Also reject if some earlier (not necessarily last) item is redundant.
            if all(ram - r < low_r or ssd - s < low_s for r, s, _ in selected):
                yield tuple(k for _, _, k in selected)
            return
        for j in range(start, len(items)):
            r, s, _ = items[j]
            if ram + r <= high_r and ssd + s <= high_s:
                yield from visit(j + 1, ram + r, ssd + s, selected + (items[j],))

    yield from visit(0, 0, 0, ())


def neighbors(x, sizes, capacities):
    """Original layout first, then unique one-move layouts in packed byte order.

    Move one stage a -> b. Return only stages exclusive to b relative to a,
    and only an inclusion-minimal set to fit b. Every row count is invariant.
    """
    x = np.asarray(x)
    sizes, capacities = (np.asarray(t, dtype=float) for t in (sizes, capacities))
    if x.ndim != 2 or x.dtype != bool or not x.size or not x.any(1).all():
        raise ValueError("Expected covered binary deployment")
    m, n = x.shape
    for table, rows in ((sizes, m), (capacities, n)):
        if table.shape != (rows, 2) or not np.isfinite(table).all() or (table < 0).any():
            raise ValueError("Invalid RAM/SSD table")
    slack = capacities - x.T @ sizes
    if (slack < 0).any():
        raise ValueError("Original layout exceeds capacity")
    # Encode flips as integers with exactly np.packbits' big-endian bit order.
    # Sorting these fixed-width, unsigned keys is equivalent to sorting the bytes.
    packed = np.packbits(x).tobytes()
    original = int.from_bytes(packed, "big")
    bits = [[1 << (8*len(packed)-1-i*n-j) for j in range(n)] for i in range(m)]
    size = list(map(tuple, sizes.tolist()))
    free = slack.tolist()
    candidates = set()
    for a in range(n):
        for b in range(n):
            forward = np.flatnonzero(x[:, a] & ~x[:, b])
            if not len(forward):
                continue
            items = [(*size[i], i) for i in np.flatnonzero(x[:, b] & ~x[:, a])]
            # Equal-footprint stages share the list of admissible returns.
            back = {}
            for k in forward:
                r, s = size[k]
                if (r, s) not in back:
                    need = r-free[b][0], s-free[b][1]
                    room = r+free[a][0], s+free[a][1]
                    back[r, s] = [sum(bits[i][a] | bits[i][b] for i in subset)
                                  for subset in _returns(items, need, room)]
                moved = original ^ bits[k][a] ^ bits[k][b]
                candidates.update(moved ^ mask for mask in back[r, s])
    data = packed + b"".join(key.to_bytes(len(packed), "big") for key in sorted(candidates))
    rows = np.frombuffer(data, np.uint8).reshape(-1, len(packed))
    return np.unpackbits(rows, axis=1, count=x.size).reshape(-1, m, n).view(bool)
