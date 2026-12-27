"""An internal stochastic layer of complete legal matrices followed by a categorical readout.

All probabilities refer to the sampled latent path. No exogenous candidate
lists or post hoc edits enter the policy. Scores and controls are separable
between latent paths, conditional on the state and the common node order.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def surrogate(proposal_lp, logits, index, estimates, outcome):
    """Exact score estimator with an independent leave-one-out baseline.

    E[loss gradient] is the gradient of expected cost when outcome is an
    actual return. A bootstrapped continuation introduces a separate TD bias.
    Removing proposal i leaves a softmax on the other paths, independent of i.
    Subtract its expectation from the proposal score using importance weights.
    The residual is corrected by integrating each learned control exactly.
    """
    if len(logits)<2 or not 0 <= index < len(logits):
        raise ValueError("invalid latent policy draw")
    lp = torch.log_softmax(logits.double(), 0)
    q = estimates.detach().double()
    with torch.no_grad():
        b = len(q)
        masked = logits.detach().double().expand(b,b).masked_fill(
            torch.eye(b,dtype=torch.bool,device=q.device), -torch.inf)
        rest = masked.softmax(1) @ q
        # Never divide by 1-p when p might round to exactly one.
        scale = -(logits.double()-torch.logsumexp(masked,1)).exp()
        scale[index] = 1.
        residual = float(outcome)-q[index]
        coeff = scale * residual + lp.exp() * (q-rest)
    return (proposal_lp.double().dot(coeff) + lp[index]*residual +
            lp.exp().dot(q-q[index]))


def physical_grid(y):
    return torch.cat((y[:,3296:4000].reshape(-1,22,32),
                      y[:,4000:6288].reshape(-1,22,104)), dim=2)


class ResourceReadout(nn.Module):
    """Learn per-resource expected residence, including extreme congestion.

    The bounded slices partition every nonnegative value without clipping the
    final remainder. The conditional expectation of their sum is the mean
    residence. They are supervision channels, never capacity constraints.
    """
    def __init__(self, width):
        super().__init__()
        self.register_buffer("edges",torch.logspace(0,10,21,dtype=torch.float32))
        self.enc = nn.Sequential(nn.Linear(width+22+2+6,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.head = nn.Sequential(nn.Linear(48*2,48),nn.SiLU(),nn.Linear(48,23))
        nn.init.normal_(self.head[-1].weight,std=.005)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, feats, grid):
        # Nominal predictor is a prior for initial logits. It never supplies
        # training labels and never suppresses any legal action.
        nominal = grid.sum(1)
        kind = torch.zeros_like(nominal)
        kind[:,:32] = 1.
        # Physical breakpoints at exact capacity are features only. The
        # dependence of congestion on each estimate is learned from events.
        rho = feats[...,137:140]
        margin = torch.cat(((rho-1.).relu(),(1.-rho).relu()),-1)
        z = torch.cat((margin,feats.sign()*feats.abs().log1p(),grid.transpose(1,2).log1p()/10.,
                       kind[...,None],nominal.log1p()[...,None]/10.), -1)
        h = self.enc(z)
        global_h = h.mean(1,keepdim=True).expand_as(h)
        raw = self.head(torch.cat((h,global_h),-1))
        prior = (nominal+1.).log()[...,None] - self.edges.log()
        # A trainable log-scale shift can correct many occupied slices
        # together, including false positive congestion under alternative P3 routes.
        logit = 3.*(prior+raw[...,22:23]) + raw[...,:21]
        # A separate tail mean retains values beyond the last slice.
        tail = F.softplus(raw[...,21]-20.)*self.edges[-1]
        mean = (logit.sigmoid() * torch.diff(self.edges,prepend=self.edges.new_zeros(1))).sum(-1)+tail
        return mean, logit, tail

    def objective(self, feats, grid, target):
        mu, logits, tail = self(feats,grid)
        y = target[...,None]
        widths = torch.diff(self.edges,prepend=self.edges.new_zeros(1))
        part = ((y-self.edges+widths)/widths).clamp(0.,1.)
        # Bernoulli cross-entropy is proper for fractional slice occupancy.
        ord_loss = F.binary_cross_entropy_with_logits(logits,part)
        rem = ((target-self.edges[-1]).relu()-tail)/self.edges[-1]
        # Poisson deviance has its minimum at the conditional arithmetic mean.
        # A common scale changes only the optimization step size.
        raw = (mu-target*torch.log(mu+1.e-6))/1.e7
        return 30.*ord_loss + rem.square().mean() + raw.mean()


class Select(nn.Module):
    """Scores are independent of other draws until the final softmax."""
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(.5))
        self.correction = nn.Sequential(nn.Linear(136*2+22+2,64),nn.SiLU(),nn.Linear(64,1))
        nn.init.normal_(self.correction[-1].weight,std=.005)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x, mu, pending, access, t):
        total = (mu.sum(1)+access).clamp_min(1.)
        log_cost = (total/1.e6).log()
        inp = torch.cat((mu.log1p()/10.,pending.log1p()/10.,x.sum(2).log1p(),
                         log_cost[:,None], t.reshape(-1,1)/168.),1)
        u = -F.softplus(self.gain)*log_cost + self.correction(inp).flatten()
        return 7.*torch.tanh(u/7.)


@dataclass
class Path:
    state: dict
    bundle: object
    index: int
    estimates: torch.Tensor
    logits: torch.Tensor
    prediction: torch.Tensor
    features: torch.Tensor
    parts: torch.Tensor
    pending: torch.Tensor
    radio: torch.Tensor

    @property
    def x(self):
        return self.bundle.x[self.index]

    @property
    def order(self):
        return self.bundle.order

    @property
    def ids(self):
        return self.bundle.ids[:,self.index]

    @property
    def logp(self):
        # Conditional path probability given order, not a marginal over banks.
        return float(self.bundle.logp.sum()+self.logits.double().log_softmax(0)[self.index])


def expand(state, n):
    return {k:v.unsqueeze(0).expand(n,*v.shape) for k,v in state.items()}


class Policy(nn.Module):
    def __init__(self, size=16, variant="F"):
        super().__init__()
        from agents.proposal176 import Proposal
        from agents.physics175 import Physical
        from agents.loads176 import WIDTH
        if size<2 or variant not in ("F","A"):
            raise ValueError("invalid bank or readout")
        self.size, self.variant = size, variant
        self.proposal = Proposal("F")
        self.select = Select()
        self.physical = Physical()
        self.resource = ResourceReadout(WIDTH)

    def score(self, x, mu, pending, radio, t):
        logits = self.select(x,mu,pending,radio,t)
        # A is an ablation, removing the learned deployment comparison.
        return logits if self.variant=="F" else logits*0.

    @torch.no_grad()
    def decode(self, state, x):
        from agents.loads176 import features
        s = expand(state,len(x))
        y = self.physical(s,x)["y"]
        feats = features(s,x,y)
        mu = self.resource(feats,physical_grid(y))[0]
        pending = torch.cat((y[:,3128:3160]+y[:,3160:3192],y[:,3192:3296]),1)
        radio = y[:,6288:].sum(1)
        logits = self.score(x,mu,pending,radio,s["t"])
        estimates = (mu.sum(1)+radio)/1.e6
        return estimates, logits, y, feats, mu, pending, radio


@torch.no_grad()
def sample(policy,state,obs,rng,forced=None):
    from agents.proposal176 import draw
    bundle = draw(policy.proposal,state,obs,rng,size=policy.size,
                  forced=forced.bundle if forced is not None else None)
    x = torch.from_numpy(bundle.x).float()
    values = policy.decode(state,x)
    probs = values[1].double().softmax(0).numpy()
    if not np.isfinite(probs).all():
        raise ArithmeticError("non-finite action probability")
    index = forced.index if forced is not None else int(rng.choice(len(x),p=probs))
    return Path(state,bundle,index,*values)


@torch.no_grad()
def replay(policy,path,obs):
    other = sample(policy,path.state,obs,np.random.default_rng(0),forced=path)
    if not np.array_equal(other.bundle.x,path.bundle.x):
        raise AssertionError("legal action replay mismatch")
    err = abs(other.logp-path.logp)
    for a,b in zip(path.bundle.steps,other.bundle.steps):
        if not torch.equal(a.valid,b.valid):
            raise AssertionError("support differs")
        err = max(err,float((a.lp[a.valid]-b.lp[a.valid]).abs().max()))
    err = max(err,float((other.logits-path.logits).abs().max()))
    if err>2.e-6:
        raise AssertionError(("replay",err))
    return err


def objective(policy,path,outcome,beta,rate):
    from agents.proposal176 import score
    proposal = score(policy.proposal,path.bundle)
    x = torch.from_numpy(path.bundle.x).float()
    logits = policy.score(x,path.parts,path.pending,path.radio,
                          path.state["t"].expand(len(x)))
    if (float((proposal.detach()-path.bundle.logp).abs().max())>2.e-6 or
            float((logits.detach()-path.logits).abs().max())>2.e-6):
        raise AssertionError("behavior mismatch before backpropagation")
    estimates = beta*(path.estimates-rate)
    return surrogate(proposal,logits,path.index,estimates,outcome)


@torch.no_grad()
def categorical_kl(old, new):
    p, q = old.double().log_softmax(0), new.double().log_softmax(0)
    return max(0.,float(p.exp().dot(p-q)))
