"""Cheap pipeline preflight tests. No training or file creation."""
import numpy as np
import pytest
import torch

from simulation.catalog192 import AP, B, M, draw, provision
from training import learn192 as train
from training.pipeline192 import ORDER, Recorder, arguments, digest, libraries


def test_comparator_detects_bit_and_metadata_changes():
    a = torch.tensor([0., 1.], dtype=torch.float64)
    assert digest(a) == digest(a.numpy().copy())
    assert digest(a) != digest(a.float())
    assert digest(a) != digest(a.reshape(1, 2))
    b = a.clone()
    b[0] = -0.
    assert digest(a) != digest(b)
    assert digest({'a': a, 'b': [1, 0.]}) == digest({'b': [1, 0.], 'a': a})
    with pytest.raises(ArithmeticError):
        digest(np.array([np.nan]))


def test_fixed_experiment_order_and_budget():
    assert ORDER == ((192961, ('original', 'solo')), (192962, ('solo', 'original')))
    for seed, order in ORDER:
        a, b = [arguments(seed, mode) for mode in order]
        assert a[2:] == b[2:] == ['--seed', str(seed), '--steps', '12', '--pairs', '2',
            '--updates', '6', '--workers', '4', '--metered', '--context', '--extend']


def test_library_binding_and_restoration_on_exception():
    engines, builds = libraries()
    assert builds['original']['sha'] != builds['solo']['sha']
    assert builds['solo']['filename'].startswith('speed_native/')
    names = ('World', 'rollout', 'start', 'grad', 'paired_gradient', 'optimize', 'forecast_step')
    initial = {k: getattr(train, k) for k in names}
    estate = provision(draw('audit', 192961))
    tape = (np.zeros((1, AP*B)), estate.rates[None, :])
    for mode, engine in engines.items():
        with pytest.raises(RuntimeError, match='intentional'):
            with Recorder().inject(engine, None):
                with train.World(estate, 1, tape=tape) as world:
                    assert world.lib._handle == engine.load()._handle
                    assert world.pins.shape == (M, estate.n)
                    assert (world.lib._handle == engines['original'].load()._handle) == (mode == 'original')
                    raise RuntimeError('intentional')
        assert all(getattr(train, name) is value for name, value in initial.items())


def test_recorder_checks_shape_and_captures_actual_gradient():
    rec = Recorder()
    with torch.random.fork_rng(devices=[]):
        net = torch.nn.Linear(2, 1).double()
    net(torch.tensor([[1., -2.]], dtype=torch.float64)).sum().backward()
    reference = train.grad(net)
    with rec.inject(train, None):
        value = train.grad(net)
    assert digest(value) == digest(reference) == digest(rec.gradients['policy_score'][0])
    value.zero_()
    assert digest(rec.gradients['policy_score'][0]) == digest(reference)
    with pytest.raises(ArithmeticError, match='forecast gradients absent'):
        rec.save(None)
