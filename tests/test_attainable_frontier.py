from itertools import product
from types import SimpleNamespace
import numpy as np

from research.DST_ZERO_FRONTIER.attainable import deletion_losses
from research.DST_ZERO_FRONTIER.dispatch_forecast import cpu_forecast


def test_marginal_removal_matches_all_serial_assignments():
    rng = np.random.default_rng(465)
    stages, scenarios, hosts = 3, 2, 4
    costs = rng.uniform(.1, 1., (stages,scenarios,hosts,hosts))
    matrix = np.array([[1,1,0,1],[1,1,1,1],[0,1,1,0]], dtype=bool)
    weights = rng.random(hosts)
    chain = [0,1,2]
    def enumerate_score(mat):
        all_paths = list(product(*(np.flatnonzero(row) for row in mat)))
        total = sum(weights[i] * min(sum(costs[k,s,src,dst] for k,(src,dst) in enumerate(zip((i,*path),path)))
                                        for path in all_paths) for s in range(scenarios) for i in range(hosts))
        return total / scenarios
    losses, original = deletion_losses(chain,matrix,costs,weights)
    assert abs(original - enumerate_score(matrix)) < 1e-12
    for k,n in zip(*np.nonzero(matrix)):
        changed = matrix.copy()
        changed[k,n] = False
        assert abs(losses[k,n] - (enumerate_score(changed)-original)) < 1e-12


def test_forecast_queuing_does_not_charge_cleared_work():
    res = SimpleNamespace(capacity=2., last=0.,
                          jobs={0: SimpleNamespace(remaining=1.,rate=2.)})
    # Two equal jobs share the CPU for a second. The pre-existing job previously finished in .5 s.
    assert cpu_forecast(res, 0., 0., 1., 'finish_pf', 1., False) == 1.
    assert cpu_forecast(res, 0., 0., 1., 'finish_pf', 1., True) == 1.5
    assert cpu_forecast(res, 0., .75, 1., 'finish_pf', 1., True) == .5


def test_softmin_loss_matches_path_deletion():
    from research.DST_ZERO_FRONTIER.attainable import soft_deletion_losses
    rng = np.random.default_rng(568)
    n, temp = 4, .035
    costs = rng.uniform(.02,.35,(3,2,n,n))
    matrices = np.ones((3,n),dtype=bool)
    matrices[1,2] = False
    weights = np.array([.4,.3,.2,.1])
    def enumerate_soft(mat):
        paths=list(product(*(np.flatnonzero(row) for row in mat)))
        return np.mean([sum(weights[i] * (-temp*np.log(sum(np.exp(-sum(
            costs[k,s,src,dst] for k,(src,dst) in enumerate(zip((i,*path),path)))/temp)
            for path in paths))) for i in range(n)) for s in range(2)])
    gains, base = soft_deletion_losses([0,1,2],matrices,np.exp(-costs/temp),weights,temp)
    np.testing.assert_allclose(base,enumerate_soft(matrices),atol=1e-13)
    for k,h in zip(*np.nonzero(matrices)):
        alt=matrices.copy()
        alt[k,h]=False
        np.testing.assert_allclose(gains[k,h],enumerate_soft(alt)-base,atol=1e-13)


def test_compulsory_cpu_overload_count_is_tight_for_relaxed_workload():
    from research.DST_ZERO_FRONTIER.forced_capacity import minimum_unfinished
    counts = np.array([2, 3, 5])
    work = np.array([2., 0., 1.5])
    excess = 4.5
    # The two heaviest requests can release only four seconds.
    assert minimum_unfinished(counts, work, excess) == 3
    assert minimum_unfinished(counts, work, 4.) == 2
    assert minimum_unfinished(counts, work, 0.) == 0
