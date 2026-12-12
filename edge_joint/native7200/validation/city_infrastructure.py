"""Fixed synthetic urban sites and bidirectional circuits. No legacy hardware imports."""
import json

from ..paths import CONFIG


def _diameter(edges):
    graph = [set() for _ in range(32)]
    for a, b in edges:
        if not (0 <= a < 32 and 0 <= b < 32) or a == b or b in graph[a]:
            raise ValueError("Invalid or repeated undirected urban link")
        graph[a].add(b)
        graph[b].add(a)
    largest = 0
    for root in range(32):
        seen = frontier = {root}
        depth = 0
        while len(seen) < 32:
            frontier = set.union(*(graph[node] for node in frontier)) - seen
            if not frontier:
                raise ValueError("Disconnected urban network")
            seen = seen | frontier
            depth += 1
        largest = max(largest, depth)
    return largest


def hardware():
    """Construct hardware only. Caller attaches service chains and work tables."""
    cfg = json.loads((CONFIG/"city_infrastructure.json").read_text(encoding="utf8"))
    roles, areas, edges, rates = [], [], [], []
    for i, area in enumerate(cfg["regions"]):
        if len(area["machines"]) != 8:
            raise ValueError("Each district needs eight sites")
        roles.extend(area["machines"])
        areas.append(area["name"])
        for kind, links in cfg["local_links"].items():
            rate = area[kind] if kind in area else cfg[kind]
            for src, dst in links:
                edges.append([8*i+src, 8*i+dst])
                rates.append(rate)
    for src, dst, rate in cfg["metro_links_Mbps"]:
        edges.append([src, dst])
        rates.append(rate)
    diameter = _diameter(edges)
    cpu, ram, ssd = zip(*(cfg["machines"][r] for r in roles))
    if (len(roles) != 32 or len(edges) != 52 or diameter > 6 or cfg["ap_Mbps"] != 300
            or min(cpu+ram+ssd+tuple(rates)) <= 0):
        raise ValueError("Incompatible urban hardware")
    return dict(key=cfg["key"], regions=areas, roles=roles, edges=edges, hop_diameter=diameter,
                cpu_CU_s=list(map(float, cpu)), ram_GiB=list(map(float, ram)), ssd_GiB=list(map(float, ssd)),
                link_Mbps_each_direction=rates, ap_Mbps=cfg["ap_Mbps"])
