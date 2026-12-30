"""REBUILD195 abstract systems. Size units GiB (resident), MB (payload), Mbps, core-s."""
from collections import deque
import numpy as np

# R1 synthetic workloads. First and last entries in each payload row are terminal I/O.
MS = [[56,132,56],[64,92,104],[124,148],[76,64,116],[112,60,84],[72,88],[44,108,104],[144,68,100]]
WIDTH = [[4,6,2],[2,4,6],[6,4],[6,2,4],[4,6,2],[2,4],[4,6,4],[4,2,6]]
PAYLOAD = [[0.5,16,12,0.032],[0.125,16,24,0.016],[0.064,32,0.02],[0.25,8,12,0.032],[0.032,20,0.5,0.064],[0.064,2,0.001],[0.25,16,28,0.25],[1,40,24,0.25]]
RAM = [[2,6,16],[16,3,5],[6,12],[12,3,8],[4,4,24],[1,3],[4,12,8],[8,6,16]]
SSD = [[6,24,112],[144,8,20],[24,64],[96,8,20],[32,8,192],[2,12],[4,56,40],[12,24,160]]
MIX = ["VVM","MSG","VS","GMS","SVM","MS","SVG","VMG"]
BASE = [16,12,9,14,10,18,10,8]


def _network(n, rng):
    sites = n // 4
    ring = rng.permutation(sites).tolist()
    edges = {tuple(sorted((a, b))) for a, b in zip(ring, ring[1:] + ring[:1])}
    total = 12 if sites == 6 else int(2.5 * sites)
    while len(edges) < total:
        edges.add(tuple(sorted(rng.choice(sites, 2, replace=False).tolist())))
    links = [10000.] * (2*n)
    graph = [[] for _ in range(sites)]
    for a, b in sorted(edges):
        graph[a].append((b, len(links)))
        graph[b].append((a, len(links)+1))
        links.extend([1000., 1000.])
    routes = []
    for source in range(sites):
        row = {source: []}
        queue = deque([source])
        while queue:
            a = queue.popleft()
            for b, link in graph[a]:
                if b not in row:
                    row[b] = row[a] + [link]
                    queue.append(b)
        routes.append(row)

    def site(i):
        return i // 4 if i < n else i-n

    def path(i, j):
        if i == j:
            return []
        return ([i] if i < n else []) + routes[site(i)][site(j)] + ([n+j] if j < n else [])

    ids = range(n+sites)
    return links, [[path(i, j) for j in ids] for i in ids]


def draw(seed, nodes=None):
    size, host, network = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    n = int(size.choice([24, 32, 40, 48])) if nodes is None else nodes
    if n not in (24, 32, 40, 48):
        raise ValueError("unsupported node count")
    ram = host.permutation([14]*(3*n//8)+[28]*(3*n//8)+[56]*(n//4)).tolist()
    perf = np.exp(host.uniform(-.4, .4, (4, n)))
    widths = sum(WIDTH, [])
    work = []
    for i, (typ, ms, p) in enumerate(zip(''.join(MIX), sum(MS, []), widths)):
        a = 'GVMS'.index(typ)
        b = (a+1+i%3) % 4
        h = [.5, .6, .7, .8][i//3 % 4]
        work.append((ms*p/1000*(h/perf[a]+(1-h)/perf[b])).tolist())
    edges = np.cumsum([0]+list(map(len, MS))).tolist()
    links, paths = _network(n, network)
    return dict(seed=seed, nodes=n, chains=[list(range(a,b)) for a,b in zip(edges, edges[1:])],
                ram=ram, ssd=[396]*n, capacity=[6.4]*n, memory=sum(RAM, []),
                storage=sum(SSD, []), parallelism=widths, work=work,
                incoming=sum([r[:-1] for r in PAYLOAD], []),
                outgoing=sum([r[1:] for r in PAYLOAD], []),
                rates=[x*n/32 for x in BASE], links=links, paths=paths,
                upload=162., download=250., terminal_rtt=.0087, local_read=2.)
