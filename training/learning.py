"""Graph actor-critic with online eligibility traces across optimizer boundaries."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from agents.deployment.distribution import rescore
from training.deployment_feedback import NOMINAL

AREA_LIMIT = 4_436_208_000.0  # native RiskClock, request-seconds


def reward(delta, stopped):
    """REBUILD150 utility. A stop and its unobserved suffix earn zero.

    An additional full period always adds positive utility. No division by
    observed lifetime. Settlement is charged to the last decision.
    """
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("invalid residence increment")
    return 0.0 if stopped else 1.0 / (1.0 + delta / NOMINAL)


@torch.no_grad()
def advantages(rewards, values, terminal, bootstrap, gamma, trace):
    """All inputs use time first. A terminal cuts both bootstrap and GAE."""
    if values.shape != rewards.shape or values.shape != terminal.shape or values.shape[1:] != bootstrap.shape:
        raise ValueError("incompatible transition axes")
    out = torch.empty_like(values)
    residual = torch.zeros_like(bootstrap)
    future = bootstrap
    for t in reversed(range(len(values))):
        discount = gamma * (~terminal[t]).float()
        delta = rewards[t] + discount*future - values[t]
        residual = delta + discount*trace*residual
        out[t] = residual
        future = values[t]
    return out


def objective(decisions, rewards, terminal, bootstrap, config):
    values = torch.stack([d.value for d in decisions])
    adv = advantages(rewards, values, terminal, bootstrap,
                     config["gamma"], config["gae_lambda"])
    returns = torch.where(terminal, rewards, adv + values.detach())
    if (returns < -1e-6).any() or (returns > 2.000001).any():
        raise ArithmeticError("discounted utility outside bounds")
    baseline = torch.stack([d.baselines for d in decisions])
    local = returns[...,None,None] - baseline.detach()
    coverage = torch.stack([d.coverage for d in decisions])
    rows = torch.stack([torch.stack([d.counts,d.locations],-1) for d in decisions])
    policy = -(coverage*adv + (rows*local).sum((-1,-2))).mean()
    critic = F.mse_loss(values, returns) + F.mse_loss(baseline,returns[...,None,None].expand_as(baseline))
    return policy + config["value_weight"]*critic, adv, critic


def forecast_loss(decisions):
    """Train only on the executed matrices, from the pre-action forecasts."""
    targets = [target for d in decisions for target in d.targets]
    truth = [torch.from_numpy(np.stack(a)).float() for a in zip(*targets)]
    losses, metrics = [], {}
    for name, actual in zip(("dispatch", "entries", "shared"), truth, strict=True):
        predicted = torch.cat([getattr(d.forecast, name) for d in decisions])
        if predicted.shape != actual.shape:
            raise ValueError("misaligned traffic targets")
        if name == "shared":
            for resource, sl in (("cpu", slice(0, 32)), ("link", slice(32, None))):
                residual = predicted[:, sl]-actual[:, sl]
                losses.append(residual.square().mean())
                # Preserve gradients on the worst observed resource even when
                # the other 103 links have very little traffic.
                hot = actual[:,sl].argmax(1,keepdim=True)
                peak_error = residual.gather(1,hot)
                losses.append(peak_error.square().mean())
                metrics[resource+"_peak_mae"] = float(peak_error.detach().abs().mean())
                metrics[resource+"_shared_mae"] = float(residual.detach().abs().mean())
        else:
            error = predicted.log1p()-actual.log1p()
            losses.append((error.square().sum(-1)/(1+(actual > 0).sum(-1))).mean())
            metrics[name+"_mae"] = float((predicted.detach()-actual).abs().mean())
    return sum(losses), metrics


class Eligibility:
    """Actor score traces for continuing lanes, stored without autograd graphs.

    The previous update already used its own bootstrap. Add only the lambda
    correction, never replay the original reward or a replacement episode.
    """
    def __init__(self, model):
        self.params = tuple(p for k,p in model.named_parameters()
                            if not k.startswith(('critic.', 'traffic.', 'number_value.', 'location_value.')))
        self.traces = {}

    def accumulate(self, decisions, steps, adv, bootstrap, decay, final=False):
        targets = adv[0]+decisions[0].value.detach()
        count = len(self.traces)
        corrections = []
        for i,(seed,period,old,trace) in self.traces.items():
            first = steps[0][i]
            if (first["seed"],first["period"]) != (seed,period+1):
                raise ArithmeticError("credit crossed an episode reset")
            change = decay*(float(targets[i])-old)
            corrections.append((change,trace))
            first["previous_advantage_delta"] = change

        following = {}
        if not final:
            scores = torch.stack([d.logp for d in decisions])
            for lane,r in enumerate(steps[-1]):
                if r["terminal"]:
                    continue
                start = max([0]+[t+1 for t,step in enumerate(steps) if step[lane]["terminal"]])
                length = len(steps)-start
                powers = scores.new_tensor([decay**j for j in reversed(range(length))])
                logp = (scores[start:,lane]*powers).sum()/scores.numel()
                grads = torch.autograd.grad(logp,self.params,retain_graph=True,allow_unused=True)
                if not start and lane in self.traces:
                    previous = self.traces[lane][3]
                    grads = tuple(g + h*decay**length if h is not None else g
                                  for g,h in zip(grads,previous,strict=True))
                following[lane]=(r["seed"],r["period"],float(bootstrap[lane]),grads)
        self.traces = following
        return corrections, count

    def apply(self, corrections):
        for change,trace in corrections:
            for p,g in zip(self.params,trace,strict=True):
                if g is not None:
                    p.grad.add_(g,alpha=-change)


@torch.no_grad()
def record_credit(model, decisions, measurements, baselines, advantages):
    """Hold state, support, k and chosen set fixed, then score under the new weights.

    Log the local loss coefficient separately from the net effect of shared
    parameters, eligibility corrections, gradient clipping and Adam.
    """
    same_sign = torch.zeros(2, dtype=torch.long)
    effective = torch.zeros_like(same_sign)
    for t, (d, rows) in enumerate(zip(decisions, measurements, strict=True)):
        after, one = rescore(model, d)
        before = torch.stack((d.counts, d.locations), -1)
        shift = after - before
        if not torch.isfinite(after).all() or (after > 1e-6).any():
            raise ArithmeticError("invalid post-update probability")
        # A forced count or full host set has no local policy degree of freedom.
        active = torch.stack((d.available > 1, d.matrix.sum(2) < d.available), -1)
        effective += active.sum((0,1))
        same_sign += ((shift * advantages[t] > 0) & active).sum((0,1))
        for i, item in enumerate(rows):
            item["domain"] = np.packbits(d.domain[i].numpy()).tobytes().hex()
            item["credit"] = dict(
                baseline=baselines[t,i].tolist(), advantage=advantages[t,i].tolist(),
                log_before=before[i].tolist(), log_after=after[i].tolist(),
                single_before=d.single_probability[i].tolist(), single_after=one[i].tolist())
    return dict(active_rows=effective.tolist(), aligned_rows=same_sign.tolist(),
                positive_stop_advantages=int(((advantages>0) & torch.tensor(
                    [[r["risk"] for r in step] for step in measurements])[...,None,None]).sum()))


class _Score(torch.nn.Module):
    """Evaluate the stored decision under a parameter map, without a new draw."""
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, decision):
        return rescore(self.actor, decision)[0]


def probe_terms(decisions, local, policy, index):
    # Rotate through the batch without looking at rewards. Only sets with a
    # genuine alternative identify both terms. Never change the rollout.
    active = torch.stack([d.matrix.sum(2) < d.available for d in decisions]).nonzero()
    if not len(active):
        return None
    t, lane, stage = active[(index * 7919) % len(active)].tolist()
    d = decisions[t]
    terms = []
    for head, score in enumerate((d.counts, d.locations)):
        loss = -score[lane, stage] * local[t, lane, stage, head] / local.shape[:2].numel()
        terms.append(torch.autograd.grad(loss, policy, retain_graph=True, allow_unused=True))
    return t, lane, stage, terms


@torch.no_grad()
def adam_without(model, optimizer, policy, omitted, clip):
    """Read-only one-step sensitivity of Adam. No step, new state, or parameter writes."""
    gradients = {p: p.grad if term is None else p.grad - term
                 for p, term in zip(policy, omitted, strict=True) if p.grad is not None}
    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients.values()]))
    scale = (clip / (norm + 1.e-6)).clamp(max=1.)
    names = {p: "actor." + key for key, p in model.named_parameters()}
    overrides = {}
    for group in optimizer.param_groups:
        if group["weight_decay"] or group["amsgrad"] or group["maximize"]:
            raise ValueError("credit probe requires unregularized Adam")
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            if p not in gradients:
                continue
            g = gradients[p] * scale
            old = optimizer.state.get(p)
            m = old["exp_avg"] if old else torch.zeros_like(p)
            v = old["exp_avg_sq"] if old else torch.zeros_like(p)
            step = int(old["step"]) + 1 if old else 1
            m = m.lerp(g, 1-beta1)
            v = v.mul(beta2).addcmul(g, g, value=1-beta2)
            denom = v.sqrt().div((1-beta2**step)**.5).add(group["eps"])
            overrides[names[p]] = p.addcdiv(m, denom, value=-group["lr"]/(1-beta1**step))
    return overrides


@torch.no_grad()
def probe_effect(model, probe, overrides, decisions, measurements):
    if probe is None:
        return
    t, lane, stage, _ = probe
    d = decisions[t]
    module = _Score(model)
    def score(params):
        y = torch.func.functional_call(module, params, (d,))[lane,stage]
        if not torch.isfinite(y).all():
            raise ArithmeticError("nonfinite attribution")
        return y
    full, no_number, no_location = [score(p) for p in overrides]
    # Check the same formula with no omission against the actual optimizer.
    actual = torch.tensor(measurements[t][lane]["credit"]["log_after"][stage],dtype=full.dtype)
    torch.testing.assert_close(full, actual, atol=2e-5, rtol=1e-6)
    measurements[t][lane]["omission"] = dict(
        stage=stage, full=full.tolist(), without_count=no_number.tolist(),
        without_location=no_location.tolist())


def update(model, optimizer, transitions, next_states, config, *, eligibility=None, final=False, next_clock=None, audit_index=None):
    decisions, measurements = zip(*transitions)
    rewards = torch.tensor([[s["reward"] for s in step] for step in measurements])
    done = torch.tensor([[s["terminal"] for s in step] for step in measurements])
    with torch.no_grad():
        _, bootstrap = model(next_states,next_clock)
    optimizer.zero_grad(set_to_none=True)
    loss, advantage, critic = objective(decisions, rewards, done, bootstrap, config)
    auxiliary = {}
    with torch.no_grad():
        values = torch.stack([d.value for d in decisions])
        targets = torch.where(done, rewards, advantage + values)
        base = torch.stack([d.baselines for d in decisions])
        local = targets[..., None, None] - base
        stop = done & (rewards == 0)
        if ((advantage[stop] > 0).any() or (local[stop] > 0).any()
                or not torch.isfinite(local).all()):
            raise ArithmeticError("invalid terminal advantage")
    if model.flow_enabled:
        observed, report = forecast_loss(decisions)
        loss = loss + observed
        auxiliary.update(traffic=report, traffic_loss=observed.detach().item())
    for t, window in enumerate(measurements):
        for i, item in enumerate(window):
            item.update(value=float(values[t,i]), advantage=float(advantage[t,i]),
                        value_target=float(targets[t,i]))
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    if eligibility is not None:
        corrections, count = eligibility.accumulate(decisions,measurements,advantage,bootstrap,
                                                    config["gamma"]*config["gae_lambda"],final)
        auxiliary.update(cross_batch=count,mean_abs_correction=sum(abs(c) for c,_ in corrections)/max(count,1))
    baseline_names = ("critic.", "number_value.", "location_value.")
    policy = [p for k,p in model.named_parameters() if not k.startswith(("traffic.",*baseline_names))]
    probe = None if audit_index is None else probe_terms(decisions, local, policy, audit_index)
    loss.backward()
    if eligibility is not None:
        eligibility.apply(corrections)
    overrides = []
    if probe is not None:
        for term in ([None]*len(policy), *probe[-1]):
            overrides.append(adam_without(model,optimizer,policy,term,config["max_grad_norm"]))
    groups = {}
    heads = ["anchor", "quantity", "location", "network", "chain", "temporal", "critic", "mix", "query", "attend", "global_attention"]
    for name in heads + (["control", "traffic", "flow_count", "flow_location"] if model.flow_enabled else []):
        grads = [p.grad.detach().square().sum() for p in getattr(model, name).parameters()
                 if p.grad is not None]
        groups[name] = math.sqrt(float(sum(grads)))
    baseline = [p for k,p in model.named_parameters() if k.startswith(baseline_names)]
    auxiliary["critic_grad"] = float(torch.nn.utils.clip_grad_norm_(
        baseline,config["max_grad_norm"],error_if_nonfinite=True))
    norm = torch.nn.utils.clip_grad_norm_(policy, config["max_grad_norm"], error_if_nonfinite=True)
    if model.flow_enabled:
        torch.nn.utils.clip_grad_norm_(model.traffic.parameters(), config["max_grad_norm"],
                                      error_if_nonfinite=True)
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ArithmeticError("invalid updated parameters")
    auxiliary.update(record_credit(model, decisions, measurements, base, local))
    probe_effect(model, probe, overrides, decisions, measurements)
    data = [row for step in measurements for row in step]
    copies = np.array([r["copies"] for r in data])
    available = np.array([r["support"] for r in data])
    auxiliary.update(single=float((copies==1).sum(1).mean()),
                         forced_single=float((available==1).sum(1).mean()),
                         support_mean=float(available.sum(1).mean()),
                         under_one=sum(not r["risk"] and r["delta"]<r["arrivals"] for r in data))
    return dict(**auxiliary, decisions=len(data),reward=float(rewards.mean()), value_loss=critic.item(), grad=float(norm),
                grad_by_head=groups, advantage_std=advantage.std(unbiased=False).item(),
                risk=sum(r["risk"] for r in data), settled=sum(r["settled"] for r in data),
                copies=sum(sum(r["copies"]) for r in data)/len(data),
                residence_s=sum(r["delta"] for r in data),
                arrivals=sum(r["arrivals"] for r in data))


def block_constraint_terms(bits, need, caps):
    """Cost and exact conditional bit differences for the two-endpoint certificate.

    bits: (batch, 2, 22, 32), with adjacent canonical columns forming 16 blocks.
    need: (22, 2), RAM/SSD per stage. caps: (32, 2) or (batch, 32, 2).
    Cost is mean stage coverage deficit plus mean normalized resource excess
    over both endpoints, all 32 columns and both resources (128 terms).

    Returns float64 cost (batch,) and delta (batch, 2, 22, 32), where each
    delta is C(bit=1)-C(bit=0) conditional on all other sampled bits. Only row
    counts and local resource totals are updated algebraically; no alternative
    deployment is constructed, selected, executed, or returned.
    """
    bits = torch.as_tensor(bits)
    if bits.ndim != 4 or bits.shape[1:] != (2, 22, 32) or not len(bits):
        raise ValueError("expected nonempty endpoint bits with shape (batch,2,22,32)")
    if not ((bits == 0) | (bits == 1)).all():
        raise ValueError("endpoint bits must be binary")
    x = bits.detach().to(dtype=torch.float64)
    need = torch.as_tensor(need, device=x.device, dtype=x.dtype)
    caps = torch.as_tensor(caps, device=x.device, dtype=x.dtype)
    if need.shape != (22, 2) or caps.shape not in ((32, 2), (len(x), 32, 2)):
        raise ValueError("invalid stage requirements or endpoint capacities")
    if (not torch.isfinite(need).all() or not torch.isfinite(caps).all()
            or (need < 0).any() or (caps <= 0).any()):
        raise ValueError("invalid resource values")
    if caps.ndim == 2:
        caps = caps.expand(len(x), -1, -1)

    counts = x.reshape(len(x), 2, 22, 16, 2).sum(-1)
    cover = counts.amin(1).sum(-1)
    use = torch.einsum("beij,iq->bejq", x, need)
    cost = (1-cover).clamp_min(0).mean(1)
    cost = cost + (use/caps[:, None]-1).clamp_min(0).mean((1, 2, 3))

    own = counts.repeat_interleave(2, dim=-1)
    other = counts.flip(1).repeat_interleave(2, dim=-1)
    without = own-x
    base = cover[:, None, :, None]-torch.minimum(own, other)
    cover0 = base+torch.minimum(without, other)
    cover1 = base+torch.minimum(without+1, other)
    delta = ((1-cover1).clamp_min(0)-(1-cover0).clamp_min(0))/22

    demand = need[None, None, :, None, :]
    used0 = use[:, :, None]-x[..., None]*demand
    limit = caps[:, None, None]
    excess0 = (used0/limit-1).clamp_min(0)
    excess1 = ((used0+demand)/limit-1).clamp_min(0)
    delta = delta+(excess1-excess0).sum(-1)/128
    return cost, delta


def coverage_constraint_terms(optional_bits, coverage, need, caps):
    """Exact local expectation credit for learned coverage plus optional bits.

    ``coverage`` has shape (batch,22,32), with exactly one selected column per
    stage. ``optional_bits`` has shape (batch,2,22,32). Their Boolean union is
    the two endpoints. The cost is normalized resource excess averaged over
    both endpoints, all columns and both resources (128 terms).

    ``optional_delta`` is C(bit=1)-C(bit=0), conditional on every other latent
    sample. It is zero where coverage already supplies the same replica.
    ``coverage_delta[b,i,j]`` is the cost added by choosing column j for stage
    i, relative to removing only that stage's coverage choice and retaining
    all optional bits. Its conditional baseline is independent of j. Thus
    multiplying these detached terms by sigmoid/softmax probabilities gives
    unbiased local expectation gradients for the static expected cost.

    Only local resource totals are evaluated. No alternative deployment is
    constructed, ranked, selected, executed, or returned.
    """
    optional_bits = torch.as_tensor(optional_bits)
    if (optional_bits.ndim != 4 or optional_bits.shape[1:] != (2, 22, 32)
            or not len(optional_bits)):
        raise ValueError("expected nonempty optional bits with shape (batch,2,22,32)")
    if not ((optional_bits == 0) | (optional_bits == 1)).all():
        raise ValueError("optional bits must be binary")
    optional = optional_bits.detach().to(dtype=torch.float64)
    base = torch.as_tensor(coverage, device=optional.device).detach()
    if base.shape != (len(optional), 22, 32):
        raise ValueError("expected coverage with shape (batch,22,32)")
    if not ((base == 0) | (base == 1)).all() or not (base.sum(-1) == 1).all():
        raise ValueError("coverage must be binary with exactly one column per stage")
    base = base.to(dtype=optional.dtype)
    need = torch.as_tensor(need, device=optional.device, dtype=optional.dtype)
    caps = torch.as_tensor(caps, device=optional.device, dtype=optional.dtype)
    if need.shape != (22, 2) or caps.shape not in ((32, 2), (len(optional), 32, 2)):
        raise ValueError("invalid stage requirements or endpoint capacities")
    if (not torch.isfinite(need).all() or not torch.isfinite(caps).all()
            or (need < 0).any() or (caps <= 0).any()):
        raise ValueError("invalid resource values")
    if caps.ndim == 2:
        caps = caps.expand(len(optional), -1, -1)

    endpoints = torch.maximum(optional, base[:, None])
    used = torch.einsum("beij,iq->bejq", endpoints, need)
    cost = (used/caps[:, None]-1).clamp_min(0).mean((1, 2, 3))
    demand = need[None, None, :, None, :]
    limit = caps[:, None, None]

    # An optional bit affects only its endpoint column, unless the shared
    # categorical choice already occupies that same cell.
    optional_used0 = used[:, :, None]-optional[..., None]*demand
    optional_excess0 = (optional_used0/limit-1).clamp_min(0)
    optional_excess1 = ((optional_used0+demand)/limit-1).clamp_min(0)
    optional_delta = (optional_excess1-optional_excess0).sum(-1)/128
    optional_delta = optional_delta*(1-base[:, None])

    # Removing the selected base cell removes only its contribution beyond O.
    # Each j below is a scalar local resource increment, not an action proposal.
    extra = (1-optional)[..., None]*demand
    coverage_used0 = used[:, :, None]-base[:, None, :, :, None]*extra
    coverage_excess0 = (coverage_used0/limit-1).clamp_min(0)
    coverage_excess1 = ((coverage_used0+extra)/limit-1).clamp_min(0)
    coverage_delta = (coverage_excess1-coverage_excess0).sum((1, 4))/128
    return cost, optional_delta, coverage_delta


def actual_constraint_terms(optional, coverage_onehot, gates, need, caps):
    """Resource violation and exact local credit for the actual latent draw.

    Optional bits have shape (B,2,22,32), coverage (B,22,32), and gates (B,16).
    Each gate chooses endpoint 0/1 for its two columns. Coverage is shared by
    both endpoints. V is the SUM of normalized RAM/SSD excess of the chosen
    columns, matching the illegal-proposal cost 2+V, with no /128 averaging.
    Quota-preserving column permutations leave V unchanged.

    Returns V, optional C(1)-C(0), coverage conditional local increments, and
    gate C(1)-C(0). The last three outputs are detached sample-based terms for
    sigmoid/softmax local expectation gradients, not candidate actions.

    Control-variate identity, at a fixed pre-action state and policy theta:
      E[(C-2-V) grad log p + grad_local E(V)] = E[C grad log p].
    This uses E[grad log p]=0 and E[V grad log p]=grad_local E(V). The local
    expectation integrates each independent latent coordinate conditional on
    the other draws, with its terms detached. C is the SAME full-episode cost
    as in the unmodified score estimator. All visited decisions remain in the
    sum; no derivative of the visited-state distribution is added locally.
    If the current illegal terminal cost is exactly 2+V, its sampled residual
    is zero and its local V gradient remains. Earlier decisions still receive
    that episode's C. Additional failure penalties must remain in the residual.
    """
    optional = torch.as_tensor(optional)
    if optional.ndim != 4 or optional.shape[1:] != (2, 22, 32) or not len(optional):
        raise ValueError("expected nonempty optional bits with shape (batch,2,22,32)")
    if not ((optional == 0) | (optional == 1)).all():
        raise ValueError("optional bits must be binary")
    optional = optional.detach().to(dtype=torch.float64)
    base = torch.as_tensor(coverage_onehot, device=optional.device).detach()
    gate = torch.as_tensor(gates, device=optional.device).detach()
    if base.shape != (len(optional), 22, 32):
        raise ValueError("expected coverage with shape (batch,22,32)")
    if not ((base == 0) | (base == 1)).all() or not (base.sum(-1) == 1).all():
        raise ValueError("coverage must be binary with exactly one column per stage")
    if gate.shape != (len(optional), 16) or not ((gate == 0) | (gate == 1)).all():
        raise ValueError("gates must be binary with shape (batch,16)")
    base = base.to(dtype=optional.dtype)
    need = torch.as_tensor(need, device=optional.device, dtype=optional.dtype)
    caps = torch.as_tensor(caps, device=optional.device, dtype=optional.dtype)
    if need.shape != (22, 2) or caps.shape not in ((32, 2), (len(optional), 32, 2)):
        raise ValueError("invalid stage requirements or endpoint capacities")
    if (not torch.isfinite(need).all() or not torch.isfinite(caps).all()
            or (need < 0).any() or (caps <= 0).any()):
        raise ValueError("invalid resource values")
    if caps.ndim == 2:
        caps = caps.expand(len(optional), -1, -1)

    gate_columns = gate.bool().repeat_interleave(2, dim=1)
    active = torch.stack((~gate_columns, gate_columns), dim=1)
    endpoints = torch.maximum(optional, base[:, None])
    used = torch.einsum("beij,iq->bejq", endpoints, need)
    column_excess = (used/caps[:, None]-1).clamp_min(0).sum(-1)
    cost = (column_excess*active).sum((1, 2))
    gate_cost = column_excess.reshape(len(optional), 2, 16, 2).sum(-1)
    gate_delta = gate_cost[:, 1]-gate_cost[:, 0]

    demand = need[None, None, :, None, :]
    limit = caps[:, None, None]
    optional_used0 = used[:, :, None]-optional[..., None]*demand
    optional_excess0 = (optional_used0/limit-1).clamp_min(0)
    optional_excess1 = ((optional_used0+demand)/limit-1).clamp_min(0)
    optional_delta = (optional_excess1-optional_excess0).sum(-1)
    optional_delta = optional_delta*(1-base[:, None])*active[:, :, None]

    extra = (1-optional)[..., None]*demand
    coverage_used0 = used[:, :, None]-base[:, None, :, :, None]*extra
    coverage_excess0 = (coverage_used0/limit-1).clamp_min(0)
    coverage_excess1 = ((coverage_used0+extra)/limit-1).clamp_min(0)
    coverage_delta = ((coverage_excess1-coverage_excess0).sum(-1)*active[:, :, None]).sum(1)
    return cost, optional_delta, coverage_delta, gate_delta



def direct_return(row, horizon):
    """One bounded terminal reward, never a fabricated suffix after risk."""
    if row.get("objective") == "absorbing_area":
        if row["status"] == "risk":
            return -2.+min(row["seconds"]/(horizon*7200), 1.)
        if row["status"] not in ("window", "settled") or not 0 <= row["area"] < 4436208000.:
            raise ValueError("invalid exposure for linear objective")
        return -row["area"]/4436208000.
    if row["status"] == "risk":
        return -1. + .5*min(row["seconds"]/(horizon*7200), 1.)
    if row["status"] not in ("window", "settled") or row["arrivals"] <= 0:
        raise ValueError("missing complete observation or no scored arrivals")
    return 1./(1.+math.log1p(row["area"]/row["arrivals"]))


def direct_credit(rows, horizon):
    """Nested leave-one-out baselines. No ranking or selecting rollouts."""
    outcomes = {(r["seed"], r["rep"]):direct_return(r, horizon) for r in rows}
    if len(outcomes) != len(rows):
        raise ValueError("duplicate episode key")
    advantages = {}
    for r in rows:
        s, d = r["seed"], r["rep"]
        different = [v for (scenario,draw),v in outcomes.items() if scenario == s and draw//2 != d//2]
        if not different or (s,d^1) not in outcomes:
            raise ValueError("training needs at least two paired quantity draws per scenario")
        peer = next(x for x in rows if x["seed"] == s and x["rep"] == (d^1))
        if r["steps"][0]["policy"]["plan"] != peer["steps"][0]["policy"]["plan"]:
            raise ArithmeticError("cold matched quantity plans diverged")
        reward = outcomes[s,d]
        advantages[s,d] = (reward-float(np.mean(different)), reward-outcomes[s,d^1])
        r["credit"] = dict(reward=reward, quantity=advantages[s,d][0], placement=advantages[s,d][1])
    return advantages


def direct_update(model, optimizers, rows, transitions, horizon):
    """On-policy REINFORCE, with separate gradients and Adam states."""
    from agents.deployment.distribution import direct_path
    advantages = direct_credit(rows, horizon)
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    # Recreate the original batch shapes and keys exactly, before any update.
    for period in sorted(set(t["period"] for t in transitions)):
        batch = [t for t in transitions if t["period"] == period]
        saved = [t["policy"] for t in batch]
        matrix, qlp, plp, _, plan = direct_path(model, [t["state"] for t in batch],
                                               [item["key"] for item in saved])
        for i, item in enumerate(saved):
            if (np.packbits(matrix[i].numpy()).tobytes().hex() != item["emitted"] or
                    np.packbits(plan[i].numpy()).tobytes().hex() != item["plan"]):
                raise ArithmeticError("policy replay differs from executed action")
        for label, lp in (("quantity_lp", qlp), ("placement_lp", plp)):
            torch.testing.assert_close(lp.detach(), lp.new_tensor([r[label] for r in saved]),
                                       atol=1e-6, rtol=1e-7)
        aq, ap = qlp.new_tensor([advantages[t["seed"], t["draw"]] for t in batch]).T
        (-(qlp*aq+plp*ap).sum()/len(rows)).backward()
    metrics = {}
    for name, net, opt in zip(("quantity", "placement"), (model.quantity, model.placement),
                              optimizers, strict=True):
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
        metrics[name+"_gradient"] = float(norm)
        opt.step()
    return metrics


def round_update(model, optimizers, rows, transitions, horizon):
    """Condition on the other random stream, then subtract a prefix-only baseline."""
    from agents.deployment.distribution import round_path
    outcomes = {(r["seed"], r["rep"]): direct_return(r, horizon) for r in rows}
    if len(outcomes) != len(rows):
        raise ValueError("duplicate trajectory")
    delta = {}
    for r in rows:
        s, d = r["seed"], r["rep"]
        y = outcomes[s, d]
        delta[s, d] = y-outcomes[s, d^2], y-outcomes[s, d^1]
        r["credit"] = dict(reward=y, quantity=delta[s, d][0], placement=delta[s, d][1])
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    stats = torch.zeros(2, 3, dtype=torch.double)
    for period in sorted(set(t["period"] for t in transitions)):
        batch = [t for t in transitions if t["period"] == period]
        saved = [t["policy"] for t in batch]
        matrix, lp, baseline, mask, *extra = round_path(model, [t["state"] for t in batch],
                                                    [item["key"] for item in saved])
        if model.joint and extra[-1].tolist() != [item["shared_intercept"] for item in saved]:
            raise ArithmeticError("sampled shared factor changed upon replay")
        if any(np.packbits(m.numpy()).tobytes().hex() != item["emitted"]
               for m, item in zip(matrix, saved, strict=True)):
            raise ArithmeticError("round policy rescore differs from action")
        torch.testing.assert_close(lp.detach().sum(1), lp.new_tensor(
            [[s["quantity_lp"], s["placement_lp"]] for s in saved]), atol=1e-6, rtol=1e-7)
        target = lp.new_tensor([delta[t["seed"], t["draw"]] for t in batch])[:, None]
        err = (target-baseline)*mask
        actor_loss = -(lp*err.detach()).sum()/len(rows)
        value_loss = err.square().sum()/mask.sum().clamp_min(1)
        (actor_loss+value_loss).backward()
        stats += torch.stack((mask.sum((0, 1)), (mask*target.square()).sum((0, 1)),
                              err.detach().square().sum((0, 1))), 1)
    metrics = {}
    modules = [("quantity", model.quantity), ("placement", model.placement)]
    if model.baseline is not None:
        modules.append(("baseline", model.baseline))
    for j, ((name, net), opt) in enumerate(zip(modules, optimizers, strict=True)):
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
        metrics[name+"_gradient"] = float(norm)
        if j < 2:
            metrics[name+"_credit"] = dict(zip(("choices", "raw_squared", "adjusted_squared"),
                                               stats[j].tolist()))
        opt.step()
    return metrics
