"""Direct local search on the physical deployment matrix under exact resource prices."""

import numpy as np

GAIN_TOL = 1e-12


def service_tables(chain, layout, steps):
    """via[stage][ingress, candidate] is the best uncongested chain via that host.

    The candidate for this stage can be inactive. Other stages must use one of
    their active hosts. This permits exact scoring of every one-replica swap.
    """
    continuation = np.zeros(layout.shape[1])
    after = {}
    for stage in reversed(chain):
        after[stage] = continuation
        active = np.flatnonzero(layout[stage])
        continuation = (steps[stage][:, active] + continuation[active]).min(axis=1)
    prefix = steps[chain[0]]
    via = {}
    for position, stage in enumerate(chain):
        if position:
            upstream = np.flatnonzero(layout[chain[position - 1]])
            prefix = (prefix[:, upstream, None] + steps[stage][upstream, :][None, :, :]).min(axis=1)
        via[stage] = prefix + after[stage][None, :]
    return via, continuation


def best_swap(layout, sizes, capacity, equal_price, weights, services, tables):
    room = capacity - layout.T @ sizes
    best = None
    best_gain = GAIN_TOL
    considered = 0
    n_nodes = layout.shape[1]
    for service, chain in enumerate(services):
        via, _ = tables[service]
        for stage in chain:
            active = np.flatnonzero(layout[stage])
            fits = (room + 1e-10 >= sizes[stage]).all(axis=1)
            targets = (~layout[stage]) & fits
            source_index, dest = np.nonzero(equal_price[active] & targets[None, :])
            if not len(dest):
                continue
            considered += len(dest)
            value = via[stage][:, active]
            first = value.argmin(axis=1)
            minimum = value[np.arange(n_nodes), first]
            second = (
                np.partition(value, 1, axis=1)[:, 1] if len(active) > 1 else np.full(n_nodes, np.inf)
            )
            without_source = np.where(
                first[:, None] == source_index[None, :], second[:, None], minimum[:, None]
            )
            with_dest = np.minimum(without_source, via[stage][:, dest])
            gains = weights[:, service] @ (minimum[:, None] - with_dest)
            choice = int(np.argmax(gains))
            if gains[choice] > best_gain:
                best_gain = float(gains[choice])
                best = (service, stage, int(active[source_index[choice]]), int(dest[choice]))
    return best, best_gain if best is not None else 0.0, considered


def optimize_matrix(env, initial):
    world = env.w
    layout = initial.copy()
    capacities = env.capacity
    equal_price = (capacities[:, None] == capacities[None, :]).all(2)
    demand = world.node_demand()
    if demand.sum() <= 0:
        raise ValueError("An opening with positive measured demand is required")
    weights = demand / demand.sum()
    services = env.c.services
    steps = (
        world.stages[:, 1, None, None] * world.path_seconds_per_mbit[None, :, :]
        + world.stages[:, 0, None, None] / world.nodes[None, None, :, 0]
    )
    tables = [service_tables(chain, layout, steps) for chain in services]

    def score():
        return float(sum(weights[:, s] @ table[1] for s, table in enumerate(tables)))

    start = score()
    moves = []
    tested = 0
    while True:
        best, gain, n = best_swap(layout, env.spec, capacities, equal_price, weights, services, tables)
        tested += n
        if best is None:
            break
        service, stage, source, dest = best
        layout[stage, [source, dest]] = False, True
        tables[service] = service_tables(services[service], layout, steps)
        moves.append({"stage": stage, "source": source, "dest": dest, "gain_seconds": gain})
    # Each resource price class retains its entire per-stage quota, a stronger
    # restriction than a total replica budget. This implies identical holding.
    for capacity in np.unique(capacities, axis=0):
        same = (capacities == capacity).all(1)
        if not np.array_equal(initial[:, same].sum(1), layout[:, same].sum(1)):
            raise AssertionError("Per-stage price-class quota changed")
    terminal = score()
    if (
        np.any(layout.T @ env.spec > capacities + 1e-8)
        or not layout.any(1).all()
        or not np.isclose(start - terminal, sum(m["gain_seconds"] for m in moves), rtol=0, atol=1e-10)
    ):
        raise AssertionError("Final resource feasibility or enumerated gains failed validation")
    return layout, {
        "proxy_initial_seconds": start,
        "proxy_final_seconds": terminal,
        "moves": moves,
        "legal_swaps_evaluated": tested,
        "terminal_legal_swaps": n,
        "terminal_gain_tolerance": GAIN_TOL,
        "no_improving_legal_swap": True,
    }
