"""Parallel random bipartite graph. The sampled adjacency itself is the action."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Action:
    action: np.ndarray
    logp: float


@dataclass
class Decision:
    value: torch.Tensor
    coverage: torch.Tensor
    counts: torch.Tensor
    locations: torch.Tensor
    domain: torch.Tensor
    matrix: torch.Tensor
    baselines: torch.Tensor
    forecast: object = None
    targets: object = None
    states: object = None
    single_probability: torch.Tensor = None

    @property
    def available(self):
        return self.domain.sum(2)

    @property
    def quantity(self):
        return self.counts.sum(1)

    @property
    def placement(self):
        return self.locations.sum(1)

    @property
    def logp(self):
        return self.coverage + self.quantity + self.placement


def count_log_probs(logits, limit):
    """Category j denotes j+1 copies. No products of continuation probabilities."""
    if (limit < 1).any() or (limit > logits.shape[-1]).any():
        raise ValueError("invalid cardinality")
    legal = torch.arange(logits.shape[-1]) < limit[..., None]
    return logits.double().masked_fill(~legal, -torch.inf).log_softmax(-1)


def subset_tables(logits, legal, max_k):
    """E[b,j,k] is the sum of products of weights for k-subsets of nodes [0,j)."""
    scores = 6*torch.tanh(logits.double()/6)
    weights = scores.exp().masked_fill(~legal, 0)
    columns = [weights.new_ones((len(weights), weights.shape[1]+1))]
    for _ in range(max_k):
        # Group k-subsets by their last member. No permutation factor.
        columns.append(F.pad((weights * columns[-1][:, :-1]).cumsum(1), (1, 0)))
    return scores, weights, torch.stack(columns, dim=2)


def sample_subset(logits, legal, counts, uniforms):
    """Exact conditional sampling without replacement by backwards inclusion."""
    if (counts < 0).any() or (counts > legal.sum(1)).any():
        raise ValueError("impossible subset")
    scores, weights, table = subset_tables(logits, legal, int(counts.max()))
    rows = torch.arange(len(logits))
    z = table[rows, -1, counts]
    if not torch.isfinite(z).all() or (z <= 0).any():
        raise ArithmeticError("invalid partition")
    with torch.no_grad():
        selected = torch.zeros_like(legal)
        remain = counts.clone()
        for j in range(legal.shape[1]-1, -1, -1):
            if not remain.any():
                break
            previous = table[rows, j, (remain-1).clamp_min(0)]
            include = weights[:, j]*previous
            exclude = table[rows, j, remain]
            prob = include/(include+exclude)
            take = (remain > 0) & (uniforms[:, j] < prob)
            selected[:, j] = take
            remain -= take.long()
        if remain.any() or (selected & ~legal).any():
            raise ArithmeticError("invalid set")
    logp = (scores*selected).sum(1)-z.log()
    return selected, logp


def mixture_likelihood(logits, legal, counts, selected, gate):
    """Exact marginal log P(set | size); components are not executed candidates."""
    n,heads,width = logits.shape
    valid = legal[:,None,:].expand_as(logits).reshape(-1,width)
    score,_,table = subset_tables(logits.reshape(-1,width),valid,int(counts.max()))
    totals = (score.view(n,heads,width)*selected[:,None,:]).sum(-1)
    z = table[:,-1].view(n,heads,-1).gather(2,counts[:,None,None].expand(n,heads,1))
    return torch.logsumexp(gate.double().log_softmax(-1) + totals - z.squeeze(2).log(),dim=-1)


def draw(logp, u):
    with torch.no_grad():
        cdf = logp.double().exp().cumsum(-1)
        total = cdf[..., -1]
        cut = torch.minimum(total*u, torch.nextafter(total, torch.zeros_like(total)))
        idx = (cdf <= cut[..., None]).sum(-1)
    return idx, logp.gather(-1, idx[..., None]).squeeze(-1)


@lru_cache(maxsize=4)
def local_sets(needs, ram, ssd):
    """Static vocabulary of subsets fitting one node. No scores or state inputs."""
    bits = torch.zeros((1,len(needs)))
    use = torch.zeros((1,2), dtype=torch.long)
    for j, cost in enumerate(needs):
        bigger = use + torch.tensor(cost)
        ok = (bigger <= torch.tensor([ram,ssd])).all(1)
        extra = bits[ok]
        extra[:,j] = 1
        bits = torch.cat((bits,extra))
        use = torch.cat((use,bigger[ok]))
    contains = torch.cat((bits.T.bool(),torch.ones(1,len(bits),dtype=torch.bool)))
    # The base measure counts each resource composition once. Permuting
    # identical resource types must not give a composition extra prior mass.
    _,group = torch.unique(torch.tensor(needs),dim=0,return_inverse=True)
    code = torch.zeros(len(bits),dtype=torch.long)
    for label in group.unique():
        same = group==label
        code = code*(int(same.sum())+1)+bits[:,same].sum(1).long()
    _,ids = code.unique(return_inverse=True)
    multiplicity = torch.stack([torch.bincount(ids[row],minlength=int(ids.max())+1)[ids]
                                for row in contains])
    return bits,use,contains,multiplicity.clamp_min(1).float().log()


def rank(logits, valid, u, n):
    """Draw a shared random permutation using Gumbels; score its first n ranks."""
    if (valid.sum(-1)<n).any():
        raise ValueError("not enough universal hosts")
    scores = logits.double().masked_fill(~valid,-1e100)
    with torch.no_grad():
        order = (scores - (-u.clamp_min(1e-30).log()).log()).argsort(-1,descending=True)
    values = scores.gather(1,order)
    logp = values - values.flip(1).logcumsumexp(1).flip(1)
    return order[:,:n],logp[:,:n].sum(1)


def domains(model,x,caps,noise):
    # A matched edge only guarantees a nonempty support. It is not fixed in
    # the output. Different stages need not select different final hosts.
    need = torch.from_numpy(model.need)
    common = (caps>=need.amax(0)).all(-1)
    scores = model.anchor(x)
    stages,lp1 = rank(scores[...,0].mean(2),torch.ones(x.shape[:2],dtype=torch.bool),noise(22),22)
    hosts,lp2 = rank(scores[...,1].mean(1),common,noise(32),22)
    marker = torch.full((len(x),32),22).scatter(1,hosts,stages)
    bits,use,contains,log_size = local_sets(tuple(map(tuple,model.need.tolist())),*caps.amax((0,1)).tolist())
    valid = contains[marker] & (use[:,0]<=caps[...,0:1]) & (use[:,1]<=caps[...,1:2])
    score = scores[...,2].transpose(1,2) @ bits.T
    law = (score-log_size[marker]).masked_fill(~valid,-torch.inf).log_softmax(-1)
    idx,lp3 = draw(law,noise(32))
    return bits[idx].transpose(1,2).bool(), lp1+lp2+lp3.sum(1)


@torch.no_grad()
def rescore(model, decision):
    """Post-update conditional log probabilities of the original action, no draw."""
    return _policy(model, decision.states, fixed=decision)


def _policy(model, states, clock=None, noise=None, fixed=None):
    x, value = model(states,clock)
    encoded = x
    caps = torch.from_numpy(np.stack([s.caps for s in states]))
    inp = model.traffic.prepare(states,x.detach()) if model.flow_enabled else None
    if inp is not None:
        # No future observations: project a distribution on all individual hosts.
        x = x + model.control(x,model.traffic.features(inp,inp.feasible))
    if fixed is None:
        domain, lp = domains(model, x, caps, noise)
    else:
        # Condition on the exact support already sampled. Nothing here is executed.
        domain, lp = fixed.domain, None
    h = model.decode(x,domain,caps)
    if inp is not None:
        features = model.traffic.features(inp,domain)
        h = h + model.control(h,features)
    att = model.attend(h).squeeze(-1).masked_fill(~domain,-torch.inf).softmax(-1)
    pooled = (h*att[...,None]).sum(2)
    size = domain.sum(2)
    number = model.quantity(pooled)
    if inp is not None:
        number = number + model.flow_count((features * att[...,None]).sum(2))
    law = count_log_probs(number, size)
    if fixed is None:
        k, counts = draw(law,noise(22))
    else:
        k = fixed.matrix.sum(2) - 1
        counts = law.gather(2, k[...,None]).squeeze(2)
    # Each row selects its unordered set conditional on its own size.
    if inp is not None and not model.location_flow:
        # Paired evaluation only. The sampled support, k and random keys stay fixed.
        if model.training:
            raise RuntimeError("location ablation is evaluation only")
        h = model.decode(encoded,domain,caps)
        att = model.attend(h).squeeze(-1).masked_fill(~domain,-torch.inf).softmax(-1)
        pooled = (h*att[...,None]).sum(2)
    embedding = model.count_key(k)
    gate = model.mix(torch.cat((pooled,embedding),-1)).flatten(0,1)
    query = model.query(h).unflatten(-1,(model.components,8))
    scores = model.location(h)+(query*embedding[:,:,None,None]).sum(-1)
    if inp is not None and model.location_flow:
        scores = scores + model.flow_location(features)
    scores = scores.flatten(0,1).transpose(1,2)
    legal = domain.flatten(0,1)
    sizes = (k+1).flatten()
    if fixed is not None:
        chosen = fixed.matrix.flatten(0,1)
    else:
        component,_ = draw(gate.double().log_softmax(-1),noise(22).flatten())
        logits = scores[torch.arange(len(component)),component]
        chosen,_ = sample_subset(logits.detach(),legal,sizes,noise(22,32).reshape(-1,32))
    loc = mixture_likelihood(scores,legal,sizes,chosen,gate)
    matrix = chosen.reshape(-1,22,32)
    if fixed is not None:
        return torch.stack((counts, loc.reshape(-1,22)), -1), law[...,0].exp()
    if (not torch.equal(matrix.sum(2),k+1) or (matrix & ~domain).any()
            or (matrix.long().transpose(1,2) @ torch.from_numpy(model.need)>caps).any()):
        raise ArithmeticError("illegal output")
    baseline = model.baselines(pooled,matrix,clock) if model.training else None
    decision = Decision(value,lp,counts,loc.reshape(-1,22),domain,matrix,baseline)
    if not torch.isfinite(decision.logp).all() or (decision.logp>1e-6).any():
        raise ArithmeticError("invalid trace probability")
    if inp is not None:
        decision.forecast = model.traffic.project(inp,matrix,True)
    decision.states = states
    decision.single_probability = law[...,0].exp().detach()
    return decision


def sample(model, states, keys, clock=None):
    if not states or len(states)!=len(keys):
        raise ValueError("expected a random key per state")
    rng = [np.random.default_rng(k) for k in keys]

    def noise(*shape):
        return torch.from_numpy(np.stack([r.random(shape) for r in rng]))

    decision = _policy(model, states, clock, noise)
    matrix = decision.matrix
    actions = []
    for row,p in zip(matrix.byte().contiguous(),decision.logp.detach().tolist(),strict=True):
        a = row.numpy()
        a.flags.writeable = False
        actions.append(Action(a,p))
    return actions,decision


@dataclass
class BlockDecision:
    """One augmented random path, not a matrix marginal probability."""
    endpoint_logp_per_bit: torch.Tensor
    gate_logp: torch.Tensor
    rank_logp: torch.Tensor
    value: torch.Tensor
    bits: torch.Tensor
    gates: torch.Tensor
    canon_matrix: torch.Tensor
    matrices: torch.Tensor
    states: object
    slot_to_node: torch.Tensor
    optional_bits: torch.Tensor = None
    coverage: torch.Tensor = None
    coverage_logp: torch.Tensor = None

    @property
    def rawbit(self):
        """The sampled Bernoulli variables, before the optional shared base."""
        return self.bits if self.optional_bits is None else self.optional_bits

    @property
    def logp(self):
        result = (self.endpoint_logp_per_bit.sum((1, 2, 3))
                  + self.gate_logp.sum(1) + self.rank_logp)
        return result if self.coverage_logp is None else result + self.coverage_logp.sum(1)


def _block_integers(value, shape, name, *, positive=False):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    raw = np.asarray(value)
    if (raw.shape != shape or not np.isfinite(raw).all()
            or (raw < (1 if positive else 0)).any()
            or (raw > np.iinfo(np.int64).max // 22).any()
            or not np.equal(raw, np.floor(raw)).all()):
        raise ValueError(f"invalid {name}")
    return raw.astype(np.int64)


def block_certificate(bits, need, caps):
    """Read-only sufficient certificate for every combination of 16 gates.

    Each gate chooses one of two learned two-column endpoints. Both endpoint
    columns must fit; each row's sum of blockwise minimum coverage must be >=1.
    No gate enumeration, action generation, parameter or bit modification.
    """
    b = _block_integers(bits, (2, 22, 32), "endpoint bits")
    if (b > 1).any():
        raise ValueError("endpoint bits must be binary")
    costs = _block_integers(need, (22, 2), "stage requirements")
    quotas = _block_integers(caps, (32, 2), "node quotas", positive=True)
    used = b.transpose(0, 2, 1) @ costs
    coverage = b.reshape(2, 22, 16, 2).sum(3).min(0).sum(1)
    bad = np.argwhere(used > quotas[None])
    return dict(legal=bool((coverage >= 1).all() and not len(bad)),
                coverage_lower=coverage.tolist(),
                column_ram_max=used[..., 0].max(0).tolist(),
                column_ssd_max=used[..., 1].max(0).tolist(),
                missing_stages=np.flatnonzero(coverage < 1).tolist(),
                resource_violations=[dict(endpoint=int(e), slot=int(j), resource=int(r),
                                          used=int(used[e, j, r]), capacity=int(quotas[j, r]))
                                     for e, j, r in bad])


def block_sample(model, states, keys, frozen=False):
    """Generate once from learned endpoints, gates and quota-preserving ranks.

    With coverage logits, C_i is categorical on all 32 slots and U_eij is
    Bernoulli. The native endpoint is B_eij = 1[C_i=j] OR U_eij. Both
    endpoints contain the same base, so every gate combination covers every
    stage; this invariant does not imply RAM or SSD feasibility. The scored
    augmented path has independent categorical, Bernoulli, gate and ranking
    factors. Redundant latent paths are retained, not treated as a matrix
    marginal probability. Frozen C and U contribute zero log probability.

    Training may return illegal matrices, which the caller must not execute.
    Frozen inference requires the separate certificate; this sampler does not
    reject, repair, retry or choose a different action after an audit failure.
    """
    if not states or len(states) != len(keys):
        raise ValueError("expected a random key per state")
    endpoints = model.endpoint_logits
    if endpoints.shape != (2, 22, 32) or not torch.isfinite(endpoints).all():
        raise ValueError("invalid endpoint logits")
    coverage_logits = getattr(model, "coverage_logits", None)
    if coverage_logits is not None and (coverage_logits.shape != (22, 32)
            or not torch.isfinite(coverage_logits).all() or coverage_logits.device != endpoints.device):
        raise ValueError("invalid coverage logits")
    caps = _block_integers(model.caps, (32, 2), "canonical quotas", positive=True)
    order = np.lexsort((caps[:, 1], caps[:, 0]))
    if not np.array_equal(order, np.arange(32)):
        raise ValueError("canonical quotas must be sorted by RAM then SSD")
    actual = [_block_integers(s.caps, (32, 2), "state quotas", positive=True) for s in states]
    for quota in actual:
        if not np.array_equal(quota[np.lexsort((quota[:, 1], quota[:, 0]))], caps):
            raise ValueError("state quotas do not match the certified canonical multiset")
    gate_logits, rank_logits, value = model(states)
    batch = len(states)
    if (gate_logits.shape != (batch, 16) or rank_logits.shape != (batch, 32)
            or value.shape != (batch,)
            or not all(torch.isfinite(t).all() for t in (gate_logits, rank_logits, value))):
        raise ValueError("invalid block policy outputs")
    device = endpoints.device
    if gate_logits.device != device or rank_logits.device != device:
        raise ValueError("mixed policy devices")
    # Every key has its own stream. Keep draw consumption identical in frozen
    # and stochastic mode, so gates and ranks can be paired without new draws.
    noise = []
    coverage_noise = []
    for key in keys:
        rng = np.random.default_rng(key)
        noise.append((rng.random((2, 22, 32)), rng.random(16), rng.random(32)))
        if coverage_logits is not None:
            # Independent draws, never recycled endpoint/gate/rank uniforms.
            # Appending preserves all three REBUILD156 streams exactly.
            coverage_noise.append(rng.random((22, 32)))
    bit_u = torch.as_tensor(np.stack([r[0] for r in noise]), device=device)
    gate_u = torch.as_tensor(np.stack([r[1] for r in noise]), device=device)
    expanded = endpoints.unsqueeze(0).expand(batch, -1, -1, -1)
    with torch.no_grad():
        raw_bits = (expanded >= 0) if frozen else (bit_u < expanded.sigmoid())
        gates = gate_u < gate_logits.sigmoid()
    if frozen:
        endpoint_lp = expanded * 0
    else:
        endpoint_lp = torch.where(raw_bits, F.logsigmoid(expanded), F.logsigmoid(-expanded))
    bits, optional_bits, coverage, coverage_lp = raw_bits, None, None, None
    if coverage_logits is not None:
        law = coverage_logits.double().log_softmax(-1).unsqueeze(0).expand(batch, -1, -1)
        with torch.no_grad():
            if frozen:
                # torch.argmax resolves ties by the first (lowest) slot.
                coverage = coverage_logits.argmax(-1).unsqueeze(0).expand(batch, -1)
            else:
                u = np.clip(np.stack(coverage_noise), np.nextafter(0., 1.), np.nextafter(1., 0.))
                gumbel = torch.as_tensor(-np.log(-np.log(u)), device=device)
                coverage = (law + gumbel).argmax(-1)
            base = F.one_hot(coverage, num_classes=32).bool()
            bits = raw_bits | base[:, None]
        optional_bits = raw_bits
        coverage_lp = (law.gather(2, coverage[..., None]).squeeze(2) * 0 if frozen else
                       law.gather(2, coverage[..., None]).squeeze(2))
    gate_lp = torch.where(gates, F.logsigmoid(gate_logits), F.logsigmoid(-gate_logits))
    canon = torch.where(gates.repeat_interleave(2, 1)[:, None], bits[:, 1], bits[:, 0])
    groups = [(np.flatnonzero((caps == quota).all(1)), quota)
              for quota in np.unique(caps, axis=0)]
    mappings, rank_lp = [], []
    for lane, quota in enumerate(actual):
        mapping = np.empty(32, np.int64)
        terms = []
        u = np.clip(noise[lane][2], np.nextafter(0., 1.), np.nextafter(1., 0.))
        gumbel = -np.log(-np.log(u))
        scores = rank_logits[lane].detach().double().cpu().numpy()
        for slots, kind in groups:
            nodes = np.flatnonzero((quota == kind).all(1))
            ranked = nodes[np.argsort(-(scores[nodes] + gumbel[nodes]), kind="stable")]
            mapping[slots] = ranked
            chosen = rank_logits[lane, torch.as_tensor(ranked, device=device)].double()
            terms.append((chosen - chosen.flip(0).logcumsumexp(0).flip(0)).sum())
        mappings.append(mapping)
        rank_lp.append(torch.stack(terms).sum())
    slot_to_node = torch.as_tensor(np.stack(mappings), device=device)
    inverse = slot_to_node.argsort(1)
    # The only map into physical node coordinates. No resource-conditioned edits.
    matrices = canon.to(torch.uint8).gather(2, inverse[:, None].expand(-1, 22, -1)).contiguous()
    decision = BlockDecision(endpoint_lp, gate_lp, torch.stack(rank_lp), value,
                             bits, gates, canon, matrices, states, slot_to_node,
                             optional_bits, coverage, coverage_lp)
    if not torch.isfinite(decision.logp).all() or (decision.logp > 1e-6).any():
        raise ArithmeticError("invalid augmented-path probability")
    actions = []
    for row, lp in zip(matrices.detach().cpu(), decision.logp.detach().cpu().tolist(), strict=True):
        raw = row.numpy()
        raw.flags.writeable = False
        actions.append(Action(raw, lp))
    return actions, decision


def solve_layout159(scores, need, caps, *, stage_utility=None, time_limit=3.0):
    """One CP-SAT deployment decision, followed by an exact read-only audit.

    Maximize sum(scores*X) + sum(stage_utility[i]*log(K_i)), subject only to
    binary X, stage coverage, RAM and SSD. The optional log-count term is an
    explicit additional objective, not a learned policy or a hidden constraint.
    All objective terms share one positive scale before integer quantization.
    A discretely concave integer count table is encoded exactly as the minimum
    of its supporting lines. Quantization can break concavity; those rows keep
    the exact Element encoding. Both encode the same table for every matrix.
    No hint, cached layout, repair, retry, or simulator call is used.

    Single-worker fixed-seed search is used; a wall-clock cutoff can still make
    runs differ across machines. FEASIBLE incumbents are returned with their
    gap. Other statuses raise without manufacturing a replacement deployment.
    """
    import math
    import time

    import ortools
    from ortools.sat.python import cp_model

    def floating(value, shape, name):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        try:
            result = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {name}") from exc
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(f"invalid {name}")
        return result

    score = floating(scores, (22, 32), "scores")
    resources = _block_integers(need, (22, 2), "stage requirements")
    quotas = _block_integers(caps, (32, 2), "node quotas", positive=True)
    if isinstance(time_limit, (bool, np.bool_)):
        raise ValueError("time_limit must be positive and finite")
    try:
        seconds = float(time_limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("time_limit must be positive and finite") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("time_limit must be positive and finite")
    utility = None if stage_utility is None else floating(stage_utility, (22,), "stage utility")
    if utility is not None and (utility < 0).any():
        raise ValueError("stage utility must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        table = np.zeros((22, 32)) if utility is None else utility[:, None]*np.log(np.arange(1, 33))
    if not np.isfinite(table).all():
        raise ValueError("stage utility log-count values exceed finite float64 range")

    divisor = max(1., float(np.abs(score).max()), float(np.abs(table).max()))
    multiplier = 100_000./divisor
    integer_score = np.rint(score*multiplier).astype(np.int64)
    integer_table = np.rint(table*multiplier).astype(np.int64)
    absolute_bound = int(np.abs(integer_score).sum())+int(np.abs(integer_table).max(1).sum())
    if absolute_bound > 726*100_000 or absolute_bound >= np.iinfo(np.int64).max:
        raise ArithmeticError("integer objective exceeds its registered bound")

    model = cp_model.CpModel()
    variables = [[model.new_bool_var(f"x_{i}_{j}") for j in range(32)] for i in range(22)]
    for row in variables:
        model.add(sum(row) >= 1)
    for j in range(32):
        for q in range(2):
            model.add(sum(int(resources[i, q])*variables[i][j] for i in range(22)) <= int(quotas[j, q]))
    objective = [int(integer_score[i, j])*variables[i][j] for i in range(22) for j in range(32)]
    utility_encodings = dict(supporting_line_minimum=0, element=0, zero=0)
    if utility is not None:
        for i in range(22):
            if not integer_table[i].any():
                utility_encodings["zero"] += 1
                continue
            benefit = model.new_int_var(0, int(integer_table[i, -1]), f"log_count_utility_{i}")
            count = sum(variables[i])
            if (np.diff(integer_table[i], n=2) <= 0).all():
                # For a concave sequence t, each adjacent secant extends above
                # every integer point. At K an adjacent line equals t[K-1].
                # Min equality (not only upper bounds) fixes the benefit even
                # for a nonoptimal FEASIBLE incumbent.
                lines = [int(integer_table[i, k])
                         + int(integer_table[i, k+1]-integer_table[i, k])*(count-(k+1))
                         for k in range(31)]
                model.add_min_equality(benefit, lines)
                utility_encodings["supporting_line_minimum"] += 1
            else:
                index = model.new_int_var(0, 31, f"count_minus_one_{i}")
                model.add(index+1 == count)
                model.add_element(index, integer_table[i].tolist(), benefit)
                utility_encodings["element"] += 1
            objective.append(benefit)
    model.maximize(sum(objective))
    validation = model.validate()
    if validation:
        raise ValueError(f"invalid CP-SAT deployment model: {validation}")
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.randomize_search = False
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.relative_gap_limit = 0.
    solver.parameters.absolute_gap_limit = 0.
    started = time.perf_counter()
    status = solver.solve(model)
    elapsed = time.perf_counter()-started
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT deployment returned {name}; no matrix emitted (elapsed={elapsed:.6f}s)")

    # Read the one returned Boolean solution directly. Audit never changes it.
    matrix = np.array([[solver.value(v) for v in row] for row in variables], dtype=np.uint8)
    copies = matrix.sum(1, dtype=np.int64)
    used = matrix.astype(np.int64).T @ resources
    if (matrix.shape != (22, 32) or (matrix > 1).any() or (copies < 1).any()
            or (used > quotas).any()):
        raise ArithmeticError("CP-SAT returned a deployment that failed the exact integer audit")
    objective_value = float(solver.objective_value)
    actual_objective = int((integer_score*matrix).sum()
                           + integer_table[np.arange(22), copies-1].sum())
    if abs(actual_objective-objective_value) > 1e-6:
        raise ArithmeticError("CP-SAT utility encoding disagrees with exact matrix objective")
    best_bound = float(solver.best_objective_bound)
    gap = max(0., best_bound-objective_value)
    scaled_linear = float(((score/divisor)*matrix).sum())
    scaled_utility = 0. if utility is None else float(((utility/divisor)*np.log(copies)).sum())
    metadata = dict(status=name, status_code=int(status), optimal=status == cp_model.OPTIMAL,
                    objective=objective_value, best_bound=best_bound, gap=gap,
                    relative_gap=gap/max(1., abs(objective_value)), objective_units="quantized_integer",
                    normalized_unquantized_objective=scaled_linear+scaled_utility,
                    normalized_linear_objective=scaled_linear, normalized_log_count_objective=scaled_utility,
                    elapsed_seconds=elapsed, solver_wall_seconds=float(solver.wall_time),
                    copies=int(copies.sum()), per_stage=copies.tolist(),
                    branches=int(solver.num_branches), conflicts=int(solver.num_conflicts),
                    scaling=dict(base=100_000, divisor=divisor, multiplier=multiplier,
                                 integer_absolute_objective_bound=absolute_bound,
                                 integer_coefficient_abs_max=int(np.abs(integer_score).max()),
                                 integer_utility_abs_max=int(np.abs(integer_table).max()),
                                 worst_case_integer_rounding_error=.5*(704+(22 if utility is not None else 0))),
                    utility_encoding=utility_encodings,
                    actual_matrix_objective=actual_objective,
                    stage_utility=None if utility is None else utility.tolist(),
                    audit=dict(legal=True, covered_stages=int((copies >= 1).sum()),
                               ram_used=used[:, 0].tolist(), ssd_used=used[:, 1].tolist()),
                    solver=dict(name="CP-SAT", version=ortools.__version__, workers=1, seed=0,
                                randomize_search=False, time_limit_seconds=seconds,
                                calls=1, hints=0, relative_gap_limit=0., absolute_gap_limit=0.))
    matrix.flags.writeable = False
    return matrix, metadata


def solver_sample159(model, states, keys, time_limit=3.0, pool=None):
    """Sample one 726-dimensional Gaussian path and solve once per state.

    The first 22 raw coordinates define explicit demand-weighted log-count
    utilities d*softplus(u)/log(2); the remaining 704 are linear pair scores.
    The fixed division makes u=0 correspond to the registered unit baseline.
    Both training and inference use this same stochastic path. All returned
    tensors are detached; policy updates must reuse the original raw sample.
    """
    from concurrent.futures import wait

    if not states or len(states) != len(keys):
        raise ValueError("expected one random key per solver state")
    with torch.no_grad():
        means, value = model(states)
        if (not isinstance(means, torch.Tensor) or not isinstance(value, torch.Tensor)
                or means.shape != (len(states), 726) or value.shape != (len(states),)
                or not means.is_floating_point() or not torch.isfinite(means).all()
                or not torch.isfinite(value).all()):
            raise ValueError("invalid solver policy outputs")
        means, value = means.detach(), value.detach()
        std = torch.as_tensor(model.std, device=means.device, dtype=means.dtype).detach()
        demand = torch.as_tensor(model.demand(states), device=means.device, dtype=torch.float64).detach()
        if std.shape != (726,) or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("invalid solver Gaussian standard deviations")
        if demand.shape != (len(states), 22) or not torch.isfinite(demand).all() or (demand < 0).any():
            raise ValueError("invalid observed stage demand")
        noise = np.stack([np.random.default_rng(np.random.SeedSequence(key)).normal(size=726) for key in keys])
        raw = means.double()+std.double()*torch.as_tensor(noise, device=means.device)
        utility = demand*F.softplus(raw[:, :22])/np.log(2.)
        logp = torch.distributions.Normal(means.double(), std.double()).log_prob(raw).sum(-1)
        if not all(torch.isfinite(t).all() for t in (raw, utility, logp)):
            raise ArithmeticError("nonfinite solver latent path")
    scores = raw[:, 22:].reshape(-1, 22, 32).cpu().numpy()
    utilities = utility.cpu().numpy()
    if pool is None:
        solved = [solve_layout159(scores[i], model.need, state.caps,
                                  stage_utility=utilities[i], time_limit=time_limit)
                  for i, state in enumerate(states)]
    else:
        jobs = []
        try:
            for i, state in enumerate(states):
                jobs.append(pool.submit(solve_layout159, scores[i], model.need, state.caps,
                                        stage_utility=utilities[i], time_limit=time_limit))
        finally:
            if jobs:
                wait(jobs)
        try:
            solved = [job.result() for job in jobs]
        except BaseException as exc:
            exc.solver_evidence = dict(
                keys=[list(key) for key in keys], raw=raw.cpu().tolist(), means=means.cpu().tolist(),
                std=std.cpu().tolist(), logp=logp.cpu().tolist(), value=value.cpu().tolist(),
                demand=demand.cpu().tolist(), utility=utilities.tolist(), scores=scores.tolist(),
                need=torch.as_tensor(model.need).cpu().tolist(), caps=[state.caps.tolist() for state in states],
                states=[{name:(getattr(state,name).tolist() if isinstance(getattr(state,name),np.ndarray)
                               else getattr(state,name)) for name in state.__dataclass_fields__} for state in states],
                outcomes=[dict(error=repr(job.exception())) if job.exception() is not None else
                          dict(state='solved_not_executed',matrix=job.result()[0].tolist(),metadata=job.result()[1]) for job in jobs])
            raise
    actions = [Action(matrix, float(lp)) for (matrix, _), lp in zip(solved, logp.cpu().tolist(), strict=True)]
    decision = dict(states=list(states), raw=raw.detach(), means=means, value=value,
                    logp=logp.detach(), metadata=[meta for _, meta in solved],
                    matrix=torch.from_numpy(np.stack([matrix for matrix, _ in solved])).to(means.device))
    return actions, decision
