"""Graph semantics, permutation symmetry, single-action and entry isolation."""
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from edge_d.urban_graph import UrbanGraphPolicy, observe
from edge_joint.native7200.validation.environment_b_design import legal
from edge_joint.native7200.validation.urban_graph_history import load_prefix
from scripts import native_7200s


@pytest.fixture(scope='module')
def inputs():
    hw, h, _ = load_prefix(23, 4)
    return hw, h, observe(hw, **h)


def test_real_graph_fields_and_directions(inputs):
    hw, h, s = inputs
    assert s.stages.endpoints.shape == (2, 36) and s.hosts.endpoints.shape == (2, 104)
    assert s.hosts.endpoints.T[::2].tolist() == hw['edges']
    assert torch.equal(s.hosts.endpoints[:, 1::2], s.hosts.endpoints[:, ::2].flip(0))
    assert torch.equal(s.stages.endpoints[:, 1::2], s.stages.endpoints[:, ::2].flip(0))
    np.testing.assert_allclose(s.hosts.attributes[:, 1], h['utilization'][-1, 32:136])
    np.testing.assert_allclose(s.pairs[:, :, 0], np.asarray(hw['work_by_host_CU']) / hw['cpu_CU_s'])
    np.testing.assert_array_equal(s.pairs[:, :, -1], h['old'])
    for k, (a, b) in enumerate(s.stages.endpoints.T.tolist()[::2]):
        assert s.stages.attributes[2*k, 0] == pytest.approx(np.log1p(hw['output_Mbit'][a]))
        assert s.stages.attributes[2*k+1, 0] == pytest.approx(np.log1p(hw['input_Mbit'][b]))
        assert s.stages.attributes[2*k:2*k+2, 1].tolist() == [1, -1]


def test_relabel_both_graphs_relabels_scores(inputs):
    _, _, s = inputs
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        net = UrbanGraphPolicy()
        a, b = torch.randperm(28), torch.randperm(32)

        def relabel(graph, order):
            return replace(graph, vertices=graph.vertices[order],
                           endpoints=order.argsort()[graph.endpoints])

        new = replace(s, stages=relabel(s.stages, a), hosts=relabel(s.hosts, b),
                      pairs=s.pairs[a][:, b])
        torch.testing.assert_close(net.scores(new), net.scores(s)[a][:, b],
                                   atol=2e-6, rtol=1e-5)


def test_one_pass_one_solution_and_live_gradients(inputs):
    hw, _, s = inputs
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        net = UrbanGraphPolicy()
    received = []
    solve = s.constraints.solve

    def track(z):
        received.append(solve(z))
        return received[-1]

    with patch.object(s.constraints, 'solve', track), patch.object(net, 'scores', wraps=net.scores) as scores:
        action = net(s, generator=torch.Generator().manual_seed(99))
    assert scores.call_count == len(received) == 1
    assert action.solution is received[0] and legal(action.solution.matrix, hw)
    action.score_loss(-3., -4.).backward()
    for block in net.children():
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
        assert any(torch.count_nonzero(p.grad) for p in block.parameters())


def test_malformed_prefix_never_enters_policy(inputs):
    hw, h, _ = inputs
    for bad in (dict(old=None), dict(old=h['old'].astype(int)), dict(counts=h['counts'][1:]),
                dict(utilization=h['utilization'] + 2)):
        with pytest.raises(ValueError):
            observe(hw, **(h | bad))


def test_launcher_has_no_physics_or_default_train_route(capsys):
    folder = 'runs/results/URBAN_D_GRAPH_20261213/dry'
    assert native_7200s.main(['audit-urban-d', '--dry-run', '--output', folder]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview['physical_execution_possible']
    assert preview['native_build_directory'] is None
    assert 'edge_joint.native7200.validation.urban_graph_audit' in preview['command']
    assert native_7200s.COMMANDS['train'] == 'edge_joint.native7200.run_formal'
    with pytest.raises(ValueError):
        native_7200s.command_for('audit-urban-d', ['--output', '../unrelated'])


def test_urban_replica_upper_bound_and_feasible_witness(inputs):
    """Post-audit capacity proof. Never supplied to the policy or solver."""
    hw, _, _ = inputs
    ram = 4 * np.array(hw['stage_ram_GiB'])
    assert np.all(ram >= 2) and np.sum(ram == 2) == 10 and np.all(ram[ram > 2] >= 3)
    assert np.sum(ram >= 11) == 7
    total = 0
    for node_ram in hw['ram_GiB']:
        capacity = int(4 * node_ram)
        assert capacity == 4 * node_ram
        # h large stages, each >=11. At most ten other stages can cost two.
        total += max(4*h + min((capacity-11*h)//2, (capacity-11*h+10)//3)
                     for h in range(capacity//11 + 1))
    assert total - 3 * np.sum(ram >= 11) == 352
    # Independently reread the single saved action, no new optimization.
    folder = native_7200s.RESULTS / 'URBAN_D_GRAPH_20261213' / 'check'
    sample = json.loads((folder / 'seed13_day23_p0.json').read_bytes())
    bits = np.frombuffer(bytes.fromhex(sample['mean']['matrix_hex']), dtype=np.uint8)
    x = np.unpackbits(bits).reshape(28, 32).astype(bool)
    assert legal(x, hw) and x.sum() == 352
