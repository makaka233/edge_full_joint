"""Exhaustive single-request minima under three different placement constraints."""
import numpy as np

from .city_f_resources import _resources
from .environment_b_build import routes
from .environment_b_pair import require


def _feasible(paths, sizes, limits):
    """Reserve all stages assigned to each site, including a return to an earlier site."""
    full = (sizes.sum(axis=0) <= limits).all(axis=1)[paths].all(axis=1)
    pinned = full & (paths == paths[:, :1]).all(axis=1)
    stage = np.ones(len(paths), dtype=bool)
    for site in paths.T:
        combined = (paths == site[:, None]) @ sizes
        stage &= (combined <= limits[site]).all(axis=1)
    require(not (full & ~stage).any(), "Complete layout excluded by stage feasibility")
    return {"full": np.flatnonzero(full), "stage": np.flatnonzero(stage),
            "pinned": np.flatnonzero(pinned)}


def compare(hw):
    """Return one row per AP and service. No shared placements or demand are used."""
    _, sizes, limits = _resources(hw)
    bandwidth = np.asarray(hw["link_Mbps_each_direction"], float)
    cpu = np.asarray(hw["cpu_CU_s"], float)
    up = float(hw["ap_Mbps"])
    payload = np.asarray(hw["input_Mbit"], float)
    work = (np.asarray(hw["work_by_host_CU"], float) if "work_by_host_CU" in hw
            else np.repeat(np.asarray(hw["work_CU"], float)[:, None], 32, axis=1))
    require(cpu.shape == (32,) and payload.shape == (28,) and work.shape == (28, 32)
            and bandwidth.shape == (len(hw["edges"]),) and np.isfinite(up) and up > 0
            and all(np.isfinite(val).all() and (val > 0).all()
                    for val in (cpu, payload, work, bandwidth)), "Invalid idle service parameters")
    transit = routes(hw)[2]  # s/Mbit along the engine's fixed hop-minimal routes
    grid = {n: np.indices((32,)*n, dtype=np.int16).reshape(n, -1).T for n in (2, 3)}
    rows = []
    for sid, chain in enumerate(hw["services"]):
        k = np.asarray(chain)
        paths = grid[len(chain)]
        options = _feasible(paths, sizes[k], limits)
        wireless = payload[k[0]]/up
        compute = (work[k, paths]/cpu[paths]).sum(axis=1)
        inter = (transit[paths[:, :-1], paths[:, 1:]]*payload[k[1:]]).sum(axis=1)
        for ap in range(32):
            access = transit[ap, paths[:, 0]]*payload[k[0]]
            total = wireless+access+compute+inter
            row = dict(ap=ap, service=sid, wireless_ms=1000*wireless)
            for mode, allowed in options.items():
                # Enumeration is lexicographic, including exact ties.
                i = int(allowed[np.argmin(total[allowed])]) if len(allowed) else None
                row[mode+"_candidates"] = len(allowed)
                row[mode+"_path"] = None if i is None else "-".join(map(str, paths[i]))
                row[mode+"_within_deadline"] = None if i is None else bool(total[i] <= 1.5)
                for suffix, values in (("_ms", total), ("_access_ms", access),
                                       ("_cpu_ms", compute), ("_inter_ms", inter)):
                    row[mode+suffix] = None if i is None else float(values[i]*1000)
            rows.append(row)
    return sorted(rows, key=lambda r: (r["ap"], r["service"]))
