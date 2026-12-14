"""Small synthetic fixtures. No training, checkpoint or native library."""
import csv
import io
import json
from itertools import product
import sys

import numpy as np
import pytest

from comparison import Constraints, CurrentWork, Inputs, aggregate, choose_node, intermediate, saa
from comparison import run


def test_transfer_pairs_require_same_trace_and_actual_two_window_rewards():
    from comparison.physical import _legacy_pair
    common = dict(trace=['a', 'b'], requests=[4, 7], prefix=[], holding=[.1, .1],
                  switching=[.2, 0.], matrix=np.packbits(np.eye(28,32,dtype=bool)).tobytes().hex())
    pair = dict(opening=1, reward_delta=1.,
                plus=dict(**common, penalized_ms=[200.,300.], rewards_by_period=[-2.3,-3.1], reward=-2.7),
                minus=dict(**common, penalized_ms=[300.,400.], rewards_by_period=[-3.3,-4.1], reward=-3.7))
    with pytest.raises(ValueError, match='Identical'):
        _legacy_pair(pair)
    larger = np.eye(28,32,dtype=bool)
    larger[0,1] = True
    pair['plus']['matrix'] = np.packbits(larger).tobytes().hex()
    assert _legacy_pair(pair) == dict(bits=1, copies=1, delta=1.)
    with pytest.raises(ValueError, match='trace'):
        _legacy_pair(dict(pair, minus=dict(pair['minus'], trace=['a','changed'])))
    with pytest.raises(AssertionError):
        _legacy_pair(dict(pair, plus=dict(pair['plus'], reward=-2.6)))


def test_transfer_is_pre_decode_and_threshold_ceiling_is_nested():
    from agents.deployment.policy import decode_scores_original
    from comparison.physical import _transfer_matrices
    rng = np.random.default_rng(863)
    z = rng.normal(size=(28,32))
    f = rng.normal(size=(28,32,2))
    steps = {13: dict(slope=[0.,1.],finish=.13)}
    arms = _transfer_matrices(z, f, steps)
    for offset in (-10., -.1, .7, 1.1, 10.):
        assert not np.any(decode_scores_original(z+offset) & ~arms['ceiling'])
    delta = f[:,:,1]-.13
    row = delta.mean(1,keepdims=True)
    for name,shift in [('full',delta), ('row',row), ('site',delta-row)]:
        np.testing.assert_array_equal(arms[name+'-13'],decode_scores_original(z+shift))


def test_transfer_wrong_history_keeps_target_work_and_model(monkeypatch):
    from comparison import physical
    def supply(x, rates):
        return dict(ratio=rates[0] / float(x.sum()))
    monkeypatch.setattr(physical, '_supply', supply)
    plans = {1: dict(prior_rps=[56],observed_rps=[112]), 2: dict(prior_rps=[84],observed_rps=[28])}
    base = np.eye(28,32,dtype=bool)
    extra = base | np.roll(base,1,axis=1)
    arms = {(13,1):dict(base=base), (13,2):dict(base=extra),
            (14,1):dict(base=extra), (14,2):dict(base=base)}
    report = physical._transfer_report(arms,plans)
    first = report['details'][0]
    assert first['prior']['wrong'] == {2:1.} and first['observed']['wrong'] == {2:2.}
    assert first['observed']['excess'] == 3. and first['observed']['wrong_excess'] == 1.
    assert report['summary']['base']['different_histories'] == 4


def test_d_audit_distinguishes_scoring_from_physical_deadline():
    from comparison.physical import _deployment_scores
    g = dict(arrivals=4,completed=3,timeout=1,mean=200.,capped=525.,native=3025.,
             services=[dict(n=4,timeout=1,completed_ms=600.)])
    scores = _deployment_scores(g)
    assert scores['native_ms']-scores['capped_ms']==2500.
    with pytest.raises(ValueError,match='Unsettled'):
        _deployment_scores(dict(g,completed=2))
    with pytest.raises(AssertionError):
        _deployment_scores(dict(g,native=525.))


def test_new_physical_scores_have_no_surcharge():
    from comparison.physical import stats
    rows = np.array([[2,.2,.02,.03,.05,.1]]*3 + [[2,7.,0,0,0,7.]])
    g = stats(rows,np.zeros(4,dtype=int))
    assert g['mean']==1900 and g['capped']==g['native']==1900
    rows[-1,0] = 3
    with pytest.raises(ValueError,match='Unsettled'):
        stats(rows,np.zeros(4,dtype=int))
    paired = native_rows()
    paired[0].update(completed=9,timed_out=1)
    with pytest.raises(ValueError,match='historical'):
        run.native(paired)
    paired[0].update(completed=10,timed_out=0,e2e_penalized_ms=1550,raw_reward=-15.7,
                     delay_metric='completed_e2e',completion_e2e_ms=1550)
    run.native(paired)


def test_d_audit_detects_shared_capacity_shortage():
    from comparison.physical import _supply
    x = np.zeros((28,32),dtype=bool)
    x[:,0] = True
    rates = np.zeros(10)
    rates[0] = 12
    # Both stages fit separately, but not together on the 6 CU/s node.
    bottleneck = _supply(x,rates)
    assert bottleneck['ratio']==pytest.approx(12*(.08+.453333333333)/6)
    assert bottleneck['hosts']==[0]
    x[1,1] = True
    assert _supply(x,rates)['ratio'] < 1


def test_d_audit_weights_completions_and_all_arrivals_separately():
    from comparison.physical import _pooled_d_scores
    a = dict(n=2,timeout=1,completed_ms=300.,capped_ms=900.,native_ms=5900.)
    b = dict(n=3,timeout=0,completed_ms=100.,capped_ms=100.,native_ms=100.)
    result = _pooled_d_scores([a,b])
    assert result['completed_ms']==150.
    assert result['capped_ms']==420.
    assert result['native_ms']==2420.


def test_deployment_value_balanced_swap(monkeypatch):
    from comparison import physical
    # The legacy SSD diagnostic needs the original paired node classes.
    nodes0 = np.tile([[20,2560],[80,12800],[60,12800],[40,5120]],(8,1)).astype(float)
    nodes0[4::8,0] = 40
    nodes0[5::8,0] = 40
    cpu = [20,5,10,5,5,5,5,5]*4
    monkeypatch.setattr(physical,'NODE',nodes0)
    monkeypatch.setitem(physical.E,'cpu',cpu)
    from comparison.physical import NODE, STAGE, E, swap_ssd
    nodes = swap_ssd()
    np.testing.assert_array_equal(nodes[:,0],NODE[:,0])
    for ids in np.arange(32).reshape(4,8):
        np.testing.assert_array_equal(np.sort(nodes[ids,1]),np.sort(NODE[ids,1]))
    def max_cpu(capacity):
        return (np.all(STAGE[:,None,:]<=capacity,axis=2)*np.asarray(E['cpu'])).max(1)
    np.testing.assert_array_equal(np.flatnonzero(max_cpu(nodes)>max_cpu(NODE)),
                                  np.flatnonzero((STAGE[:,1]>2560)&(STAGE[:,0]<=20)))


def test_joint_capacity_preserves_totals_and_whole_placements():
    from comparison.physical import E, NODE, STAGE, CHAINS, initial, validate
    assert sum(E['cpu']) == 250
    np.testing.assert_array_equal(NODE.sum(0),[1600,220160])
    assert sorted(k for chain in CHAINS for k in chain)==list(range(28))
    for chain in CHAINS:
        assert np.all(NODE>=STAGE[chain].sum(0),axis=1).any()
    for seed in (41,42,43):
        validate(initial(seed),True)


def test_location_control_preserves_site_capacity_and_colocation():
    from comparison.physical import E, NODE, initial, rotate_equivalent_sites
    x = initial(41)
    y = rotate_equivalent_sites(x)
    assert not np.array_equal(x,y)
    np.testing.assert_array_equal(x@x.T, y@y.T)
    np.testing.assert_array_equal(x@NODE, y@NODE)
    np.testing.assert_array_equal(x@E['cpu'],y@E['cpu'])


def test_stratified_blocks_cover_history_and_preserve_gaps():
    from comparison.physical import PLAN, stratified_pilot
    a = np.zeros(2000, PLAN)
    a['src'] = np.arange(len(a))//100
    a['t'] = np.arange(len(a))*.2
    p = stratified_pilot(a,np.random.default_rng(900))
    np.testing.assert_array_equal(p['src'],np.repeat(np.arange(20),20))
    assert np.all(np.diff(p['t'])>0)
    assert np.isclose(np.diff(p['t']),.2).sum()>=360


def test_switch_gain_decomposition():
    from comparison.physical import value_summary, DAYS
    def row(a,b,ms):
        return dict(arrivals=a+b,completed=a+b,mean=ms,capped=ms,between=0.,
                    services=[dict(n=n,completed_ms=n*ms,timeout=0) for n in [a,b]+[0]*8])
    first = [row(30,10,100) for _ in DAYS]
    other = [row(30,10,150) for _ in DAYS]
    other[-1] = row(30,10,50)
    r,_ = value_summary(dict(SS=first,keep0=other,FD=first,SD=first))
    assert r['best']=='SS'
    assert r['winners'][-1]=='keep0'
    np.testing.assert_allclose(r['components'],[-6,0,16])


def test_identical_mix_has_no_relaxed_reallocation_gain():
    from comparison.physical import NODE, fast_node_diagnostic
    counts = np.ones((5,32,10),dtype=int)
    counts[1] *= 8
    result = fast_node_diagnostic(counts,NODE)
    assert result['adaptive_ms'] == pytest.approx(result['static_ms'])
    assert result['cpu'][1] == pytest.approx(8*result['cpu'][0])
    assert result['service_tv_from_first'] == [0.]*5


def test_catalog(capsys):
    run.catalog()
    out = capsys.readouterr().out
    assert all(label in out for label in (*run.SCHEMES, *run.LEVELS))
    assert len(run.LEVELS) == 9 and len(run.WORLDS) == 36
    assert sum(len(cfg["levels"]) for cfg in run.LEVELS.values()) == 43


def test_chain_aggregation_preserves_first_input_and_last_output():
    stages = [[1, 4, 3, 2, 6], [2, 3, 8, 4, 1]]
    chains = [[0, 1]]
    changed = intermediate(stages, chains, 2.)
    assert changed[0][2] == changed[1][1] == 6 and stages[0][2] == 3
    assert aggregate(changed, chains) == [[3, 4, 8, 6, 7]]
    with pytest.raises(ValueError):
        intermediate(stages, chains, -1)


def test_deterministic_schedule_and_static_search():
    work = CurrentWork((1., 4.), (0., 0.), (0., 0.), (10.,), (0.,), ((), (0,)), 2., 1.)
    assert choose_node(work, [True, True]) == 1
    assert choose_node(work, [True, False]) == 0
    spec = np.ones((2, 2))
    c = Constraints(spec, spec)
    inputs = Inputs(np.array([1., 4.]), np.ones(2), np.ones((2, 5)),
                    np.array([[0., .1], [.1, 0.]]), [[0, 1]], spec, spec)
    budget = json.loads((run.PACKAGE / "budget.json").read_bytes())
    budget.update(population=2, generations=1, replications=2, search_request_samples=10,
                  validation_request_samples=25)
    x = saa(inputs, c, np.ones((2, 1)), np.eye(2, dtype=bool), budget, 123)
    assert c.legal(x["matrix"]) and not x["statistical_optimality_certified"]


def native_rows():
    return [dict(eval_plan_seed=11, original_plan_identity="f"*64, d=d, s="late",
                 traffic_scale=1., physical_seconds=7200, arrived=10, completed=10, timed_out=0,
                 e2e_penalized_ms=ms, raw_reward=-.01*ms - .2, holding_cost=.2, replicas=35,
                 model="frozen_native_P7_resource_Q",
                 physical_verify=dict(code=0, conservation_error=0., capacity_error=0.))
            for d, ms in (("early", 500), ("late", 400))]


def test_json_and_exclusive_output(tmp_path, monkeypatch):
    path, out = tmp_path/"raw.json", tmp_path/"out.json"
    path.write_text(json.dumps(native_rows()))
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["comparison", "--input", str(path), "--output", str(out)])
    run.main()
    group = json.loads(out.read_bytes())["groups"][0]
    assert group["delta_vs_reference"]["D_late_S_late"]["e2e_penalized_ms"] == -100
    with pytest.raises(SystemExit):
        run.main()


@pytest.mark.parametrize("bad", [dict(traffic_scale=.5), dict(d="early"), dict(d="other"),
    dict(original_plan_identity="e"*64), dict(physical_seconds=24), dict(arrived=11, completed=11),
    dict(completed=9), dict(eval_plan_seed=13), dict(holding_cost=-1), dict(raw_reward=float("nan")),
    dict(e2e_penalized_ms=float("inf")), dict(model="different"), dict(physical_verify={"code": 2})])
def test_bad_native_pair(bad):
    rows = native_rows()
    rows[1].update(bad)
    with pytest.raises(ValueError):
        run.native(rows)


def historical_rows():
    for env, seed, p in product(sorted(run.WORLDS), run.SEEDS, run.SCHEMES):
        yield dict(job=f"{env}.{seed}.{p}", status="complete", environment=env, seed=seed,
                   scheme=p, requests=30, task_e2e=.4, task_penalized=.4, p99=.7, reward=-4.2,
                   holding=1., initial=.2, switch=.3, total=1.5,
                   censored=0, dropped=0, severe=0, terminal=0, changes=0)


def make_csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def test_historical_complete(tmp_path):
    rows = list(historical_rows())
    result = run.historical(make_csv(rows), tmp_path)
    assert len(rows) == 360 and len(result["groups"]) == 72
    assert result["groups"][0]["request_sha256"] is None
    for invalid in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            run.historical(make_csv(invalid), tmp_path)


@pytest.mark.parametrize("bad", [dict(requests=31), dict(total=4), dict(reward="nan"),
                                 dict(status="pending"), dict(changes=-1), dict(environment="S1.2")])
def test_bad_history(tmp_path, bad):
    rows = list(historical_rows())
    rows[0].update(bad)
    with pytest.raises(ValueError):
        run.historical(make_csv(rows), tmp_path)


def test_original_receipt_mismatch(tmp_path):
    row = next(historical_rows())
    job = row["job"]
    expected = {k: row[k] for k in ("seed", "scheme", "environment")}
    plan = dict(models={str(row["seed"]): {"P1": {"sha256": "c"*64}}}, jobs={job: expected})
    folder = tmp_path/"jobs"/job
    folder.mkdir(parents=True)
    receipt = dict(status="complete", physical_GS=168, gradients=0, model={"sha256": "c"*64},
                   **expected, metrics={"requests": 81}, request_sha256="b"*64,
                   network_calls={"D": 168, "S": 2100, "T": 0})
    (folder/"receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Receipt mismatch"):
        run.verify_receipt(tmp_path, plan, job, row["seed"], "P1", {"requests": 30})
    with pytest.raises(ValueError, match="Scheme mismatch"):
        run.verify_receipt(tmp_path, plan, job, row["seed"], "P1", {"requests": 81})

def test_regional_factorial_conserves_each_resource_and_allows_whole_chains(monkeypatch):
    from comparison import physical
    # Preserve the original high-speed vs storage-rich pair for the prior experiment.
    fixture = physical.balanced_nodes()['A']
    cpu = np.array(physical.E['cpu'])
    fixture[cpu==13,1] = 8960
    fixture[(cpu==6)&(fixture[:,0]==64),1] = 11520
    monkeypatch.setattr(physical,'NODE',fixture)
    from comparison.physical import E, NODE, STAGE, initial, regional_nodes
    cpu = np.array(E['cpu'])
    for ram,ssd in product(range(2),repeat=2):
        n = regional_nodes(ram,ssd)
        initial(41,n)
        np.testing.assert_array_equal(np.sort(n.reshape(4,8,2),axis=1),
                                      np.sort(NODE.reshape(4,8,2),axis=1))
        assert ((n!=NODE).sum(0)==[8*ram,8*ssd]).all()
        assert np.all((n[cpu==13,1]>=STAGE[12,1])==bool(ssd))


def test_regional_persistence_separates_ties():
    from comparison.physical import signed_runs
    assert signed_runs([1.,4.,0.,1.,-1.,-2.,3.])==[2,1,-2,1]


def test_balanced_service_footprints_and_regional_budgets():
    from comparison.physical import balanced_nodes, STAGE, E, CHAINS, initial
    speed = np.array(E['cpu'])
    for key,n in balanced_nodes().items():
        np.testing.assert_array_equal(n.reshape(4,8,2).sum(1),np.tile([400,55040],(4,1)))
        large = (speed==6)&(n[:,0]==64)
        for s in (1,4):
            assert np.all((n[large]>=STAGE[CHAINS[s]].sum(0)).all(1)==(key!='A'))
        assert np.all(n[speed==10,0]==(80 if key=='C' else 64))
        initial(41,n)


def test_balanced_expected_arrival_work():
    from comparison.physical import E, S, CHAINS
    c = E['evolving']
    rates = (np.asarray(c['active_fraction'])*c['population_by_primary_service']
             *c['registered_fraction']*c['arrival_intensity_multiplier']/c['mean_interval_s'])
    pref = np.asarray(c['preference_alpha'])
    rates[c['personal_services']] = rates[0]*pref/pref.sum()
    work = np.array([sum(S['work'][k] for k in chain) for chain in CHAINS])
    assert .51*.90 < rates@work/sum(E['cpu']) < .53*.90

def test_cpu_bound_competing_stages_and_exhaustive_subsets():
    from comparison.physical import cpu_bound
    rng = np.random.default_rng(17)
    for _ in range(10):
        x = np.eye(6,dtype=bool) | (rng.random((6,6))<.2)
        cpu = rng.uniform(2,13,6)
        d = rng.uniform(.1,9,6)
        bound = cpu_bound(x,d,cpu)
        exact = max(d[m].sum()/cpu[x[m].any(0)].sum()
                    for m in map(np.array,product([False,True],repeat=6)) if m.any())
        assert bound['ratio']==pytest.approx(exact)
    x = np.array([[1,0],[1,0],[0,1]])
    assert cpu_bound(x,np.array([4,4,2]),np.array([6,14]))['ratio']==pytest.approx(8/6)

def test_overload_is_backlog_not_request_loss():
    from comparison.physical import overloaded_intervals
    m = overloaded_intervals(np.eye(2),np.array([[122,8],[121,1]]),
                             np.arange(2),np.ones(2),np.array([1.,8.]),120)
    assert m==dict(intervals=2,peak_ratio=pytest.approx(122/120))

def test_demand_history_audit_uses_same_target_hours():
    from comparison.physical import demand_history_audit
    a = np.arange(1,97).reshape(1,96,1,1)*np.ones((3,1,4,10))
    rising = demand_history_audit(a)
    assert rising['previous']*12==pytest.approx(rising['daily'])
    repeating = demand_history_audit(np.tile(a[:,:12],(1,8,1,1)))
    assert repeating['daily']==0 and repeating['previous']>0

def test_match_profiles_preserve_budget_and_enable_joint_hosts():
    from comparison.physical import E, STAGE, CHAINS, match_nodes, initial
    old,new = match_nodes().values()
    for n in (old,new):
        np.testing.assert_array_equal(n.reshape(4,8,2).sum(1),np.tile([400,55040],(4,1)))
        initial(41,n)
    small = old[:,0]==32
    assert small.sum()==12
    assert np.all(new[small]>=STAGE[[14,15]].sum(0))
    assert np.all(new[np.asarray(E['cpu'])==7.5]>=STAGE[19])
    assert all(any(np.all(row>=STAGE[c].sum(0)) for c in CHAINS) for row in new)


def test_forecast_keeps_past_windows_separate():
    from comparison.physical import rate_forecast
    rates = np.zeros((2,10))
    rates[0,5],rates[1,4] = 100,80
    f = rate_forecast(rates)
    np.testing.assert_array_equal(f[13:].reshape(-1,10),rates)
    assert f[0]==pytest.approx(1-np.exp(-.5)) and f[2]==2
    assert f[3:13].sum()==pytest.approx(.90*147.80413333)
    for bad in [[],[np.full(10,np.nan)],[np.ones(9)],[np.full(10,-1)]]:
        with pytest.raises(ValueError):
            rate_forecast(bad)

def test_joint_fluid_bound_counts_shared_host_and_path_once_per_transfer():
    from comparison.physical import initial, flow_bound, E, S, CHAINS, validate_configuration
    from copy import deepcopy
    x = initial(41)
    k = CHAINS[0][0]
    host, = np.flatnonzero(x[k])
    tables = deepcopy(validate_configuration()['effective_configuration']['compiled_tables'])
    rates = np.zeros((32,10))
    rates[host,0] = 10
    cpu = 10*sum(S['work'][i] for i in CHAINS[0])/E['cpu'][host]
    assert flow_bound(x,rates,tables)==pytest.approx(max(cpu,10*S['input'][k]/E['ap_mbps']))
    src = (host+1)%32
    rates[host,0] = 0
    rates[src,0] = 10
    e = tables['ROUTE'][src][host][0]
    tables['BANDWIDTH'][e] = 1.
    assert flow_bound(x,rates,tables)==pytest.approx(10*S['input'][k])

def test_capacity_choice_prefers_cover_then_unchanged_planning_order():
    from comparison.physical import capacity_choice
    assert capacity_choice([.98,.52,.74])==0
    assert capacity_choice([1.071,.96,.92])==1
    assert capacity_choice([1.2,1.14,1.06])==2
    assert capacity_choice([1.+1.e-9,.89])==0
    with pytest.raises(ValueError):
        capacity_choice([float('nan')])

def test_pf_floor_accounts_for_backlog_and_idle_time():
    from comparison.physical import completion_floor
    assert completion_floor(np.array([0.,0.,1.,10.]),1.)==pytest.approx(6.)
    assert completion_floor(np.array([]),1.)==0.


def test_pf_censored_and_unmatched_cohorts_have_no_gain():
    from comparison.physical import pf_contrast
    g = dict(complete=True,arrivals=4,mean=200.,wireless=20.,first=30.,between=50.,
             cpu=100.,p99=300.,above_1500=0)
    missing = dict(complete=False,arrivals=4,pending=3)
    pair = pf_contrast([g,missing],[g,g])
    assert pair['gain'] is None and pair['by_window']==[0.,None]
    with pytest.raises(ValueError):
        pf_contrast([g],[dict(g,arrivals=3)])

def test_static_winner_requires_proof_against_incomplete_candidates():
    from comparison.physical import pf_winner
    row = dict(a=dict(arrivals=1,complete=True,mean=10.),
               b=dict(arrivals=1,complete=False))
    assert pf_winner([row],['a','b'],[{'b':11}])=='a'
    assert pf_winner([row],['a','b'],[{'b':9}]) is None


def test_d_response_identifies_stage_and_position_changes():
    from comparison.physical import _d_response
    from math import erf, sqrt
    x = np.zeros((28,32))
    assert _d_response(x,x,.5)['tv_bound']==0
    shift = _d_response(x,x+.01,.5)
    assert shift['position_rms']==pytest.approx(0.)
    assert shift['row_rms']==pytest.approx(.01)
    y = x.copy()
    y[0,:2] = [.5,-.5]
    r = _d_response(x,y,.5)
    assert r['row_rms']==0 and r['position_rms']==pytest.approx(sqrt(.5/896))
    assert r['kl']==pytest.approx(1) and r['tv_bound']==pytest.approx(erf(.5))
    with pytest.raises(ValueError):
        _d_response(x,y,0)


def test_d_controls_require_matrix_identity_and_matched_physics():
    from comparison.physical import initial, _d_control, _d_match
    from hashlib import sha256
    x = initial(41).astype(np.uint8)
    c = dict(replicas=dict(a=np.flatnonzero(x)),hashes=dict(a=sha256(x.tobytes()).hexdigest()))
    np.testing.assert_array_equal(_d_control(c,'a'),x)
    c['hashes']['a'] = 'stale'
    with pytest.raises(ValueError):
        _d_control(c,'a')
    g = dict(complete=True,arrivals=10,pending=1,max_pending=2,above_1500=3,
             extra_count=5,mean=400.,p95=500.,p99=600.,maximum=2000.,wireless=100.,
             first=100.,between=50.,cpu=150.,last_after_boundary=.01)
    _d_match(g,g)
    for mismatch in [dict(complete=False),dict(arrivals=11),dict(pending=0)]:
        with pytest.raises(ValueError):
            _d_match(dict(g,**mismatch),g)
    with pytest.raises(AssertionError):
        _d_match(dict(g,p99=599.),g)


def test_joint_output_matches_enumeration_with_shared_ram_and_ssd():
    from comparison.physical import joint_binary_output
    stage = np.array([[2,1],[1,2],[1,1]])
    node = np.array([[2,3],[3,2],[2,2]])
    feasible = []
    for bits in product((0,1),repeat=9):
        x = np.array(bits).reshape(3,3)
        if x.any(1).all() and np.all(x.T@stage<=node):
            feasible.append(x)
    assert len(feasible)>1
    for scores in np.random.default_rng(17).normal(size=(8,3,3)):
        x,info = joint_binary_output(scores,stage,node)
        assert info['status']==0 and any(np.array_equal(x,y) for y in feasible)
        assert info['score']==pytest.approx(max((y*scores).sum() for y in feasible))
    assert joint_binary_output(scores,stage,node*0)[0] is None
    with pytest.raises(ValueError):
        joint_binary_output(scores*np.nan,stage,node)


def test_joint_output_can_express_any_given_legal_matrix():
    from comparison.physical import initial,joint_binary_output
    from agents.deployment.policy import decode_scores_original
    for target in [initial(41),decode_scores_original(np.ones(896))]:
        z = 2.*target-1
        x,info = joint_binary_output(z)
        assert info['status']==0
        np.testing.assert_array_equal(x,target)
        np.testing.assert_array_equal(decode_scores_original(z),target)


def test_d_margin_components_and_minimum_change():
    from comparison.physical import d_score_margin
    a = np.eye(3,dtype=np.uint8)
    b = np.ones_like(a)
    mean = np.arange(9.).reshape(3,3)
    z = mean-11.
    m = d_score_margin(a,b,z,mean,mean*.1)
    assert m['total']>0
    assert m['total']==pytest.approx(m['bias']+m['network']+m['noise'])
    assert m['total']==pytest.approx(m['stage']+m['position'])
    diff = a.astype(float)-b
    moved = z-m['min_l2_for_reference']*diff/np.linalg.norm(diff)
    assert (moved*diff).sum()==pytest.approx(0.)
    for old,ref in [(b,a),(a,a)]:
        assert d_score_margin(old,ref,z,mean,mean)['min_l2_for_reference']==0


def test_independent_d_gradient_matches_gaussian_and_invariant_baseline():
    import torch
    from comparison.physical import _paired_decision_loss
    mu = torch.zeros((4,896),dtype=torch.float64,requires_grad=True)
    z = mu[:,None,:]+torch.randn(4,2,896,generator=torch.Generator().manual_seed(13))
    reward = torch.tensor([[-4.,-2.],[-8.,-8.],[-1.,-5.],[-2.,-3.]],requires_grad=True)
    loss,_ = _paired_decision_loss(mu,z,reward,.5)
    loss.backward()
    expected = -(reward[:,0]-reward[:,1])[:,None]*(z[:,0]-z[:,1])/(2*4*896*.5**2)
    torch.testing.assert_close(mu.grad,expected)
    assert reward.grad is None and torch.count_nonzero(mu.grad[1])==0
    other,_ = _paired_decision_loss(mu,z.flip(1),reward.flip(1)+25,.5)
    torch.testing.assert_close(other,loss)
    with pytest.raises(ValueError):
        _paired_decision_loss(mu,z[:,:1],reward,.5)
