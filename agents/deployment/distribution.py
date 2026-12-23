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
