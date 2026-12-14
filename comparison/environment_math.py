"""ENV_MATH01. Fixed-input fluid bounds and transition arithmetic, no simulator."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack

from simulation.native.configuration import _cpp_array
from simulation.native.inputs import ENVIRONMENT as E, SERVICES as S, TRAINING
from simulation.native.paths import RESULTS, PROJECT
from simulation.reward import holding_cost, legal, switch_cost

CHAINS = S['services']
CPU = np.asarray(E['cpu'])
WORK, SIZE = (np.asarray(S[key]) for key in ('work', 'input'))
STAGE = np.column_stack([S['ram_stage'], S['ssd_stage']])
NODE = np.column_stack([E['ram_node'], E['ssd_node']])
OWNER = np.repeat(np.arange(len(CHAINS)), list(map(len, CHAINS)))
FULL = np.array([sum(WORK[c]) for c in CHAINS])
UP = SIZE[[c[0] for c in CHAINS]]
H = E['long_demand']['macro_seconds']
EPS = 1.e-7


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(out, filename, obj):
    with (out/filename).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def tables():
    text = (PROJECT/'simulation/native/scenario.hpp').read_text(encoding='utf-8')
    t = {k: _cpp_array(text, k) for k in ('ROUTE_L', 'ROUTE', 'PATH_TIME', 'BANDWIDTH',
                                           'CPU', 'INPUT', 'WORK')}
    for k, a in [('BANDWIDTH', E['directed_bandwidth_mbps']), ('INPUT', SIZE),
                 ('CPU', CPU), ('WORK', WORK)]:
        np.testing.assert_array_equal(t[k], a)
    links = [pair for u, v, _ in E['edges'] for pair in ((u, v), (v, u))]
    dist = np.full((32, 32), 100)
    np.fill_diagonal(dist, 0)
    for a, b in links:
        dist[a, b] = 1
    for j in range(32):
        dist = np.minimum(dist, dist[:, j, None]+dist[j, :])
    np.testing.assert_array_equal(t['ROUTE_L'], dist)
    for a, b in np.ndindex(32, 32):
        u, cost = a, 0.
        for e in t['ROUTE'][a][b][:dist[a,b]]:
            if e < 0 or links[e][0] != u:
                raise ValueError('Non-contiguous route')
            u = links[e][1]
            cost += 1/t['BANDWIDTH'][e]
        if u != b or abs(t['PATH_TIME'][a][b]-cost) > 1.e-12:
            raise ValueError('Route endpoints or times inconsistent')
    return t


def sparse(rows, m, n):
    i, j, v = zip(*rows)
    return coo_matrix((v, (i, j)), shape=(m, n)).tocsr()


def solve(cost, a, b, eq, rhs):
    p = linprog(cost, A_ub=a, b_ub=b, A_eq=eq, b_eq=rhs, method='highs',
                options={'primal_feasibility_tolerance': 1.e-9,
                         'dual_feasibility_tolerance': 1.e-9})
    if not p.success:
        raise ValueError(p.message)
    # Independent primal feasibility, weak-duality and optimal-value checks.
    y, z = p.eqlin.marginals, p.ineqlin.marginals
    gap = p.fun - (rhs @ y + b @ z)
    error = max(abs(eq @ p.x-rhs).max(), (a @ p.x-b).max(), -p.x.min(),
                z.max(), (eq.T @ y+a.T @ z-cost).max(), abs(gap)/max(1., abs(p.fun)))
    if error > EPS:
        raise ArithmeticError(f'Primal/dual error {error}')
    return float(p.fun), float(error)


class Envelope:
    """Flows on consecutive stages of a fixed installation. One variable per handoff."""
    def __init__(self, x, t):
        if x.dtype != bool or not legal(x):
            raise ValueError('An actual feasible binary deployment is required')
        self.layout = x
        # Compress out uninstalled (stage,node) rows. No state-dependent routing.
        row = {(k, j): 320+i for i, (k, j) in enumerate(zip(*x.nonzero()))}
        balance, burn, n = [], [], 0
        for s, chain in enumerate(CHAINS):
            for pos, k in enumerate(chain):
                prev = range(32) if not pos else np.flatnonzero(x[chain[pos-1]])
                for u in prev:
                    origin = 10*u+s if not pos else row[chain[pos-1], u]
                    for j in np.flatnonzero(x[k]):
                        # The flow index is independent of route hop count.
                        col = n
                        n += 1
                        balance.append((origin, col, 1.))
                        if pos+1 < len(chain):
                            balance.append((row[k,j], col, -1.))
                        burn.append((j, col, WORK[k]/CPU[j]))
                        for e in t['ROUTE'][u][j][:t['ROUTE_L'][u][j]]:
                            burn.append((32+e, col, SIZE[k]/t['BANDWIDTH'][e]))
                        if pos == 0:
                            burn.append((136+u, col, SIZE[k]/E['ap_mbps']))
        self.eq = sparse(balance, 320+len(row), n)
        self.beq = hstack([self.eq, np.zeros((self.eq.shape[0], 1))], format='csr')
        self.capacity = sparse(burn, 168, n)
        self.peak = hstack([self.capacity, -np.ones((168, 1))], format='csr')
        scales = np.r_[np.zeros(32), np.ones(104), np.zeros(32)]
        self.link = hstack([self.capacity, -scales[:, None]], format='csr')
        self.link_rhs = 1.-scales
        self.cost = np.r_[np.zeros(n), 1.]
        # Unit resource seconds per request, summed across sequential visits.
        self.solo = np.asarray(self.capacity.sum(0)).ravel()
        k, j = np.nonzero(x)
        n = len(k)
        self.ceq = coo_matrix((np.ones(n), (k, np.arange(n))), shape=(28, n+1)).tocsr()
        cons = coo_matrix((1./CPU[j], (j, np.arange(n))), shape=(32, n)).tocsr()
        self.cpu = hstack([cons, -np.ones((32, 1))], format='csr')
        self.cpu_cost = np.r_[np.zeros(n), 1.]

    def evaluate(self, rates):
        if rates.shape != (32, 10) or (rates < 0).any() or rates.sum() == 0:
            raise ValueError('Invalid counts per second')
        rhs = np.zeros(self.eq.shape[0])
        rhs[:320] = rates.ravel()
        demand = rates.sum(0)[OWNER]*WORK
        c, err1 = solve(self.cpu_cost, self.cpu, np.zeros(32), self.ceq, demand)
        joint, err2 = solve(self.cost, self.peak, np.zeros(168), self.beq, rhs)
        radio = float((rates @ UP).max()/E['ap_mbps'])
        if joint+EPS < max(c, radio):
            raise ArithmeticError('Relaxation stronger than the joint constraint')
        beta = delay = None
        error = max(err1, err2)
        if max(c, radio) <= 1+EPS:
            beta, err3 = solve(self.cost, self.link, self.link_rhs, self.beq, rhs)
            error = max(error, err3)
            if (beta > 1+EPS) != (joint > 1+EPS) and min(abs(beta-1), abs(joint-1)) > EPS:
                raise ArithmeticError('Inconsistent bandwidth sensitivity')
        if joint <= 1+EPS:
            seconds, err4 = solve(self.solo, self.capacity, np.ones(168), self.eq, rhs)
            delay = float(1000*seconds/rates.sum())
            error = max(error, err4)
        return dict(cpu=c, joint=joint, radio=radio, wire_factor=beta,
                    solo_balanced_ms=delay, max_residual=error)

def rates_and_memory():
    cfg = E['evolving']
    names = ('regional', 'service', 'local')
    scales = np.array([cfg[n+'_hours'] for n in names], float)
    sigmas = np.array([cfg[n+'_log_sd'] for n in names])
    # First moments conditional on unit intensity factors. Personal slots split their rate.
    source = (np.array(cfg['population_by_primary_service'])*cfg['registered_fraction']
              *np.array(cfg['active_fraction']))
    alpha = np.array(cfg['preference_alpha'])
    personal = cfg['personal_services']
    source[personal] = source[personal[0]]*alpha/alpha.sum()
    base = (source*cfg['arrival_intensity_multiplier']*TRAINING['traffic_scale']
            /np.array(cfg['mean_interval_s']))
    variance = np.expm1(sigmas**2)
    lags = []
    for hours in (0, 2, 6, 12, 24, 48, 72, 168):
        surv = np.exp(-hours/scales)
        lags.append(dict(hours=hours, unchanged=float(surv.prod()),
                         correlation=float(((1+variance*surv).prod()-1) /
                                           ((1+variance).prod()-1))))
    services = []
    for s, chain in enumerate(CHAINS):
        size = STAGE[chain].sum(0)
        fit = (NODE >= size).all(1)
        services.append(dict(service=s, work=float(FULL[s]), input_mbit=float(UP[s]),
            intermediate_mbit=float(SIZE[chain[1:]].sum()), ram_ssd=size.tolist(),
            whole_hosts=int(fit.sum()), whole_cpu=float(CPU[fit].sum()),
            base_rps=float(base[s]), cu_per_s=float(base[s]*FULL[s])))
    return dict(services=services, base_rate=float(base.sum()), base_cpu_load=float(base@FULL/CPU.sum()),
                base_uplink_mbps=float(base@UP), joint_wait_hours=float(1/(1/scales).sum()),
                product_cv=float(np.sqrt((1+variance).prod()-1)), lags=lags)


def transition(x, y):
    if not legal(x) or not legal(y):
        raise ValueError('Cannot reason about illegal endpoints')
    extra = np.maximum(0., (x | y).T @ STAGE-NODE)
    misses = extra > 1.e-6
    weight = TRAINING['reward']['delay_weight']
    switch = float(switch_cost(x, y))
    delta = float(holding_cost(y)-holding_cost(x))
    # Positive threshold means X->Y must reduce delay by at least this many ms.
    return dict(new=int((y & ~x).sum()), removed=int((x & ~y).sum()),
                disjoint=int((~(x & y).any(1)).sum()),
                ram_over=int(misses[:,0].sum()), ssd_over=int(misses[:,1].sum()),
                blocked_nodes=int(misses.any(1).sum()),
                extra_ram_ssd=extra.sum(0).tolist(), peak_extra=extra.max(0).tolist(),
                switch_fee=switch, hold_delta=delta,
                delay_threshold_ms={n:1000*(delta+switch/n)/weight for n in (1,3,12,24)})


def stats(seq):
    seq = np.asarray(seq, float)
    if not seq.size:
        return None
    return dict(n=int(seq.size), mean=float(seq.mean()), minimum=float(seq.min()),
                median=float(np.median(seq)), p95=float(np.quantile(seq,.95)), maximum=float(seq.max()))


def summarize(rows):
    return dict(n=len(rows), cpu_over=sum(z['cpu'] > 1+EPS for z in rows),
                joint_over=sum(z['joint'] > 1+EPS for z in rows),
                wire_only=sum(z['wire_factor'] is not None and z['wire_factor'] > 1+EPS for z in rows),
                max_error=max(z['max_residual'] for z in rows),
                **{k: stats([z[k] for z in rows if z[k] is not None])
                   for k in ('joint','wire_factor','solo_balanced_ms')})


def changes(panel):
    # Lower bound on changing capacity labels in the finite reference family.
    # The cost of changing at a boundary is one. No layout is returned to a policy.
    ok = np.array([[z['joint'] <= 1+EPS for z in rows] for rows in panel.values()])
    price = np.zeros(len(ok))
    for mask in ok.T:
        if mask.any():
            price = np.where(mask, np.minimum(price, price.min()+1), np.inf)
    return dict(no_member=int((~ok.any(0)).sum()), all_members=int(ok.all(0).sum()),
                best_one_misses=int((~ok).sum(1).min()), changes_lower=int(price.min()))


def run(out, reference):
    """Study archived arrivals. Nothing here steps an engine or opens a new seed."""
    root = RESULTS/'ENV_REVIEW_20261214/run01'
    cold = RESULTS/'LEGACY_DST01/run01'
    inputs = [root/'controls.npz', root/'validation_cuts.json', RESULTS/'D03/run01/evaluation.npz',
              RESULTS/'D04/run01/closed_counts.npz', cold/'arrivals-1.npy', cold/'proposal-1.npz']
    expected = json.loads((Path(__file__).resolve().parents[1]/'research/ENV_MATH01/inputs.json').read_bytes())
    for path, value in expected.items():
        if digest(PROJECT/path) != value:
            raise ValueError(f'Unexpected input {path}')
    if any(p.relative_to(PROJECT).as_posix() not in expected for p in inputs):
        raise ValueError('Unregistered records')
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    t = tables()
    save(out,'moments.json',rates_and_memory())
    layouts = dict(np.load(inputs[0]))
    matrices = dict(np.load(inputs[2]))
    transitions = []
    for row in json.loads(inputs[1].read_bytes())['switches']:
        name = row['label']
        data = transition(matrices[name+'-0'], matrices[name+'-'+row['arm']+'-1'])
        if abs(row['fee'] - data['switch_fee']) > 1.e-9:
            raise ValueError('Switch fee differs from the original record')
        transitions.append(dict(label=name, arm=row['arm'], **data))
    save(out, 'transitions.json', dict(observed=transitions,
         references={k+' to '+j: transition(x,y) for k,x in layouts.items()
                     for j,y in layouts.items() if k != j}))
    arrivals = np.load(inputs[4])
    counts = np.bincount(10*arrivals['src']+arrivals['svc'], minlength=320).reshape(32,10)
    cold_layout = np.load(inputs[5])['layout']
    if not (len(arrivals)==5571 and arrivals['t'].min()>=0 and arrivals['t'].max()<30):
        raise ValueError('Wrong observation interval')
    archive = dict(np.load(inputs[3]))
    if set(archive) != {'7401','8402','93151','93152'} or any(
            a.shape != (168,32,10) or np.any(a < 0) for a in archive.values()):
        raise ValueError('Wrong arrival panel')
    controls = {k: Envelope(x,t) for k,x in layouts.items()}
    small = {k: m.evaluate(counts/30.) for k,m in controls.items()}
    small['legacy'] = Envelope(cold_layout,t).evaluate(counts/30.)
    save(out,'cold.json',small)
    summary, allrows, comparisons = {}, {k:[] for k in layouts}, []
    for seed, trace in archive.items():
        result = {}
        for key, model in controls.items():
            rows = [model.evaluate(q/H) for q in trace]
            for i in (0, 83, 167):
                original = reference(layouts[key].astype('uint8'), trace[i]/H, t)
                comparisons.append(abs(original-rows[i]['joint']))
            allrows[key].extend(rows)
            result[key] = rows
            print(seed, key, summarize(rows)['joint_over'], flush=True)
        save(out,seed+'.json',result)
        summary[seed] = dict(fixed={k:summarize(v) for k,v in result.items()}, **changes(result))
    if max(comparisons) > EPS:
        raise ArithmeticError('Joint flow mismatch to comparison.physical.flow_bound')
    save(out,'summary.json',dict(sha=sha, by_seed=summary, fixed={k:summarize(v) for k,v in allrows.items()},
         transition_stats={k:stats([q[k] for q in transitions]) for k in
                           ('blocked_nodes','ram_over','ssd_over','disjoint','hold_delta','switch_fee')},
         transition_threshold={n:stats([q['delay_threshold_ms'][n] for q in transitions])
                               for n in (1,3,12,24)}))
    save(out,'manifest.json',dict(sha=sha, study='ENV_MATH01', inputs=expected, numpy=np.__version__,
         scipy=scipy.__version__, physical_seconds=0, updates=0, reference_checks=len(comparisons),
         max_difference=max(comparisons), epsilon=EPS, outputs={p.name:digest(p)
             for p in sorted(out.glob('*.json')) if p.name != 'manifest.json'}))
