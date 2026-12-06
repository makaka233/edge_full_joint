import numpy as np
import torch

from edge_joint.graph_placement import Observation
from edge_joint.graph_value import legacy_components,mix,returns
from scripts import dst_stable_ds as run


def fixture():
    return Observation(nodes=torch.zeros(32,20),edges=torch.zeros(4,5),
        edge_index=torch.tensor([[0,1,2,3],[1,2,3,0]]),stages=torch.zeros(28,12),
        chain=torch.tensor([[0,1],[1,2]]),chain_edge=torch.zeros(2,1),pairs=torch.zeros(28,32,26),plan=torch.ones(20))


def test_paired_cold_graph_components_and_actor():
    obs=fixture()
    models=[run.Learners(20261113,arm) for arm in run.ARMS]
    a,b,c=models
    torch.testing.assert_close(a.d(obs),b.d(obs),rtol=0,atol=0)
    torch.testing.assert_close(b.d(obs),c.d(obs,run.INITIAL),rtol=0,atol=0)
    b0=b.critic(obs,torch.zeros(12))
    torch.testing.assert_close(b0,c.critic(obs,torch.zeros(12)),rtol=0,atol=0)
    loss,_=b.critic.loss(b0[None],torch.tensor([[3.,-10.]]))
    loss.backward()
    assert all(p.grad is not None for p in b.critic.parameters())
    assert all(p.grad is None for p in b.d.parameters())


def test_component_bootstrap_and_legacy_scalar():
    rows=[dict(constraint=dict(c=2.,causal_g=-1.)) for _ in range(8)]
    tail=torch.tensor([5.,8.])
    x=returns(rows,.99,tail)
    terminal=returns(rows,.99,torch.zeros(2))
    assert np.allclose((x-terminal)[0].numpy(),.99**8*tail.numpy())
    gate=run.Learners(20261117,"A").gate
    state=torch.linspace(0,1,12)
    for lam in (0.,run.INITIAL,500.):
        gate.multiplier=lam
        torch.testing.assert_close(mix(legacy_components(gate,state),lam),gate(state)[1])
