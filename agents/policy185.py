"""Raw-observation actor. No execution-factor lookup, scoring oracle or annealing."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agents.reach178 import Reach

S, N, L = 22, 32, 104
STOP = S*N


def value(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.Tanh())


def graph_input(s, prev, history):
    # Only scale the units of raw telemetry. No CPU/work, route minimum,
    # stage-host match or candidate outcome is calculated here.
    st, nodes = s['stages'], s['nodes']
    types = st[:, 0].astype(int)
    d = np.array(s['history'].transpose(2, 1, 0)[types], copy=True)
    valid = np.broadcast_to(s['valid'], d.shape)
    carry = np.zeros_like(s['carry'])
    carry[:,:,::2] = np.log1p(s['carry'][:,:,::2])/10.
    prior = np.zeros((S, N+L, 4))
    if prev is not None:
        prior[:, :N, 0] = prev['od'].sum(1)
        prior[:, N:, 0] = np.einsum('sij,ije->se',prev['od'],s['routes'])
        prior[:, :, 1] = prev['served']
        prior[:, :, 2:] = prev['interference'].transpose(1, 0, 2)
    h = np.concatenate((carry, np.log1p(prior)/10.), axis=2)
    if not history:
        d = np.zeros_like(d)
        valid = np.zeros_like(valid)
        h = np.zeros_like(h)
    # Bin units in requests/s and tens of G-work/s. Unobserved transfer
    # times and simulator reservation estimates are not actor inputs.
    raw = np.concatenate((d, valid, s['previous'][:, :, None], h[:, :N],
            np.broadcast_to(st[:, None, 1:]/[3, 4, 2, 128, 128, 24, 384], (S,N,7)),
            np.broadcast_to(nodes[None]/[20, 32, 512], (S,N,3))), axis=2)
    wire = np.concatenate((h[:, N:], np.broadcast_to(s['links'][None, :, 2:]/4000., (S,L,1))), axis=2)
    return value(raw), value(wire), value(np.array(s['routes'], copy=True))


def relations(stages):
    same = stages[1:, 0] == stages[:-1, 0]
    return np.flatnonzero(same), np.flatnonzero(same)+1


def distribution(logit, allowed, noise, pick):
    active = np.where(allowed, logit, -np.inf)
    chosen = int(np.argmax(active+noise)) if pick is None else pick
    if not allowed[chosen] or not np.isfinite(active[chosen]):
        raise ValueError("illegal categorical choice")
    v = active-active.max()
    z = np.exp(v)
    prob = z/z.sum()
    lp = v-np.log(z.sum())
    return chosen, lp[chosen], -np.dot(lp[allowed], prob[allowed])


class Actor(nn.Module):
    """One joint law over stage, host and STOP sequences at constant temperature."""
    def __init__(self, variant='graph', ablate='none'):
        super().__init__()
        if variant not in ('graph', 'pair', 'blind') or ablate not in (
                'none', 'identity', 'graph', 'history', 'prefix', 'uniform'):
            raise ValueError('unknown model')
        self.variant, self.ablate, self.temperature = variant, ablate, 1.
        self.pair = nn.Parameter(torch.randn(32,8)*.01, requires_grad=variant!='blind')
        self.stop = nn.Parameter(torch.randn(1)*.01)
        self.repeats = nn.Parameter(torch.randn(1)*.01)
        if variant != 'pair':
            self.stage = nn.Parameter(torch.randn(S,8)*.03)
            self.site = nn.Parameter(torch.randn(S,N)*.01)
            self.edge = mlp(9, 12, 4)
            self.encode = mlp(67+8+4+2, 32, 16)
            self.cross = mlp(16*4, 24, 12)
            self.head = nn.Linear(12, 8)
            self.source = nn.Linear(12, 6)
            self.target = nn.Linear(12, 6)
            nn.init.normal_(self.target.weight, std=.01)
            nn.init.zeros_(self.target.bias)
            self.route = nn.Linear(4, 1, bias=False)
            for p in [self.head.weight, self.head.bias, self.route.weight]:
                nn.init.normal_(p, std=.01)

    def forward(self, s, prev):
        kernel = torch.tensor(s['kernel'], dtype=torch.long).reshape(S,1)
        hardware = torch.tensor(s['hardware'], dtype=torch.long).reshape(1,N)
        loc = self.pair[kernel, hardware]
        if self.ablate=='identity' or self.variant=='blind':
            loc = torch.zeros_like(loc)
        job = torch.zeros(S)
        stop = self.stop
        repeat = self.repeats.expand(S)
        host = torch.zeros_like(loc)
        road = loc.new_zeros(S,N,N)
        coupling = loc.new_zeros(S,S,N)
        marginal = torch.zeros_like(loc)
        halt = torch.zeros_like(loc)
        if self.variant!='pair' and self.ablate not in ('graph', 'uniform'):
            raw, links, r = graph_input(s, prev, self.ablate!='history')
            edge = self.edge(links)
            # Directional message over actual routes, and phase/host context.
            incident = torch.einsum('je,sed->sjd', r.mean(0), edge)
            u = self.encode(torch.cat((raw,self.stage[:,None].expand(-1,N,-1),incident,
                    value(s['workers'])[None,:,None].expand(S,N,1)/10.,
                    loc[:,:,None]), -1))
            a,b = relations(s['stages'])
            left, right = torch.zeros_like(u), torch.zeros_like(u)
            left[b], right[a] = u[a], u[b]
            v = self.cross(torch.cat((u, left, right, u.mean(0,keepdim=True).expand_as(u)), -1))
            out = self.head(v)
            loc = loc+self.site+out[:,:,0]
            job = out[:,:,1].mean(1)
            repeat = repeat+out[:,:,2].mean(1)
            host = out[:,:,3]
            stop = stop+out[:,:,4].mean()
            # Condition on the actual host and identity of previous additions.
            # Every stage can send an independent learned same-host message.
            marginal,halt=out[:,:,6],out[:,:,7]
            coupling=torch.einsum('inh,jnh->ijn',self.target(v),self.source(v))/6.**.5
            # At a prefix, each deployed neighbor sends one learned message.
            road = torch.einsum('ije,se->sij',r,self.route(edge).squeeze(-1))
            road = road + torch.diag_embed(out[:,:,5])
        if self.ablate=='prefix':
            host, road = torch.zeros_like(host), torch.zeros_like(road)
            coupling = torch.zeros_like(coupling)
            marginal, halt = torch.zeros_like(marginal), torch.zeros_like(halt)
        output = (loc, job, repeat, host, road, stop, coupling, marginal, halt)
        if self.ablate=='uniform':
            output = tuple(torch.zeros_like(v) for v in output)
        return tuple(v.double() for v in output)

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, record=None, categorical_seed=None, cache_physical=False):
        loc, job, repeat, host, road, stop, coupling, marginal, halt = (v.numpy() for v in self(s,prev))
        rng = np.random.default_rng(np.random.SeedSequence([
            int(seed), int(categorical_seed or 0), int(sign<0)]))
        noise = rng.gumbel(size=(STOP+1,S+1+N)) if record is None else None
        st = s['stages']
        masks = Reach(st, s['nodes'])
        x = np.zeros((S,N), dtype=bool)
        k = np.zeros(S)
        count = np.zeros(N)
        acts, choices, probs, entropies = [], [], [], []
        stage_masks, node_masks = [], []
        for t in range(STOP+1):
            allowed = masks.allowed(x)
            m = np.empty(S+1, bool)
            m[:-1] = allowed.any(1)
            m[-1] = k.min()>0
            if not m.any():
                raise ArithmeticError("non-extendible prefix")
            a = None if record is None else int(record['actions'][t])
            scores = np.empty(S+1)
            scores[:-1] = job+repeat*k+(x*marginal).sum(1)
            scores[-1] = stop[0]+(x*halt).sum()/max(1,t)
            # Conditional stage mass is one. STOP competes with CONTINUE,
            # independently of the number of still feasible stages.
            if m[-1] and m[:-1].any():
                scores[:-1] -= np.logaddexp.reduce(scores[:-1][m[:-1]])
            i, lp, entropy = distribution(scores, m, noise[t,:S+1] if a is None else 0.,
                                           None if a is None else a//N)
            stage_masks.append(m)
            choices.append(int(allowed.sum())+int(m[-1]))
            if i==S:
                probs.append(lp)
                entropies.append(entropy)
                acts.append(STOP)
                break
            logits = loc[i]+host[i]*count+(coupling[i]*x).sum(0)
            if i and st[i-1,0]==st[i,0]:
                logits += x[i-1]@road[i]
            if i<S-1 and st[i+1,0]==st[i,0]:
                logits += road[i+1]@x[i+1]
            j, lq, h = distribution(logits, allowed[i], noise[t,S+1:] if a is None else 0.,
                                     None if a is None else a%N)
            probs.append(lp+lq)
            entropies.append(entropy+h)
            node_masks.append(allowed[i].copy())
            acts.append(i*N+j)
            x[i,j] = True
            k[i] += 1
            count[j] += 1
        if acts[-1]!=STOP or (record is not None and (not np.array_equal(record['x'],x)
                                or not np.array_equal(record['actions'],acts))):
            raise ArithmeticError("inconsistent sampled action")
        return dict(x=x.astype(np.uint8),actions=np.asarray(acts),logp=np.asarray(probs),
                    choices=np.asarray(choices),entropy=np.asarray(entropies),forced=choices[-1]==1,
                    z=np.empty(0),logz=0.,stage_masks=np.stack(stage_masks),node_masks=np.stack(node_masks))

    def score(self, s, prev, trace):
        # Reconstruct the exact pre-action matrix at each draw. No future
        # placements, routing outcomes or work measurements enter the law.
        loc, job, repeat, host, road, stop, coupling, marginal, halt = self(s,prev)
        actions = trace['actions']
        rows = torch.tensor(actions//N, dtype=torch.long)
        idx = torch.arange(len(rows)-1)
        i, j = rows[:-1], torch.tensor(actions[:-1]%N, dtype=torch.long)
        additions = loc.new_zeros(len(rows),S,N)
        additions[idx+1,i,j] = 1.
        x = additions.cumsum(0)
        total = torch.arange(len(rows),dtype=x.dtype).clamp(min=1.)
        ending = stop+(x*halt).sum((1,2))/total
        stage = torch.cat((job+repeat*x.sum(2)+(x*marginal).sum(2),ending[:,None]),1)
        stage = stage.masked_fill(~torch.as_tensor(trace['stage_masks']),-torch.inf)
        # A forced stop has no stage distribution. Zero its safe normalizer
        # before the final masked softmax so autograd never sees 0/0.
        has_stage = torch.as_tensor(trace['stage_masks'][:,:-1].any(1))
        stage_mass = stage[:,:-1].masked_fill(~has_stage[:,None],0.).logsumexp(1)
        stage = torch.cat((stage[:,:-1]-stage_mass[:,None],stage[:,-1:]),1)
        placement = loc[i]+host[i]*x[:-1].sum(1)+(coupling[i]*x[:-1]).sum(1)
        a,b = relations(s['stages'])
        upstream = torch.zeros(S, dtype=torch.bool)
        following = torch.zeros(S, dtype=torch.bool)
        upstream[b], following[a] = True, True
        nxt = (i+1)%S
        placement = placement+torch.einsum('bi,bij->bj',x[idx,i-1],road[i])*upstream[i,None]
        placement = placement+torch.einsum('bij,bj->bi',road[nxt],x[idx,nxt])*following[i,None]
        placement = placement.masked_fill(~torch.as_tensor(trace['node_masks']),-torch.inf)
        law = stage.log_softmax(1)[torch.arange(len(rows)),rows]
        node = placement.log_softmax(1)[idx,j]
        return torch.cat((law[:-1]+node,law[-1:]))


def load(path, ablate='none'):
    data = torch.load(Path(path), map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net = Actor(data['variant'], ablate)
    net.load_state_dict(data['net'])
    return net.eval()

