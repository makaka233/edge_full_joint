"""Scale and physical-shortest-route regression (32 nodes/52 undirected links)."""
from types import SimpleNamespace
import numpy as np
import networkx as nx
from edge_joint.multiscale.native_sparse import NativeSparseFluid


def make_world():
    n=32
    links=[(i,(i+1)%n) for i in range(n)]
    links += [(i,(i+7)%n) for i in range(20)]
    assert len({tuple(sorted(x)) for x in links})==52
    graph=nx.Graph()
    for u,v in links:graph.add_edge(u,v,weight=1.)
    directed=[(u,v,200.) for a,b in links for u,v in [(a,b),(b,a)]]
    edge_id={(u,v):i for i,(u,v,_) in enumerate(directed)}
    routes=[]
    for src in range(n):
        paths=nx.single_source_dijkstra_path(graph,src,weight='weight')
        routes.append([tuple(edge_id[a,b] for a,b in zip(paths[dst],paths[dst][1:])) for dst in range(n)])
    sizes=[3]*8+[2]*2
    assert sum(sizes)==28
    services=[];k=0
    for sz in sizes:services.append(list(range(k,k+sz)));k+=sz
    return SimpleNamespace(c=SimpleNamespace(n=n,k=28,services=services),
        nodes=np.array([[120.,128.,256.,300.,node//8] for node in range(n)]),
        stages=np.array([[1.,0.5,1.,0.3,0.4] for _ in range(28)]),
        directed=directed,routes=routes)


def test_topology_52_links_and_28_stage_scalability():
    w=make_world()
    sim=NativeSparseFluid(w)
    p=np.ones((28,32,32))/32
    layout=np.ones((28,32),dtype=bool)
    sim.set_dispatch(layout,p)
    # One typed CPU resource per node, 104 directed wired resources, 32 wireless.
    assert len(sim.capacities)==32+104+32
    assert sim.operation_count<250_000
    assert sim._kernel.nnz<sim.operation_count*32
    # All capacities are positive; distributions are normalized without inventing a fixed quota.
    rate=np.full((32,10),.001)
    r=sim.advance(1800.,rate,dt=30.)
    assert abs(r['admitted']-576.)<1e-7
    assert abs(r['admitted']-r['completed']-r['pending'])<1e-7
    assert r['source']=='sparse_fluid_approximation'
    assert sim.snapshot().approximate
