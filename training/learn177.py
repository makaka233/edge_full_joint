"""On-policy Monte Carlo credit with independent model paths and prefix forks.

No rollout calls the simulator except the action at row zero. Returns include
natural settlement. The physical predictor is fixed until actor replay ends.
"""
import copy
import numpy as np
import torch
from torch import nn
from agents.actor177 import Actor177, state_batch, tensor, mlp
from agents.physical177 import Physical177, resource_table

UNIT = 1.e8  # fixed unit in request-seconds, no reward shaping or clipping


def coefficients(real, model, forks, alpha):
    """Score multipliers for one sampled path and L independent pairs.

    Each branch contributes only at its assigned fork. The two action scores
    at that index replace the unpaired model score, never supplement it.
    Leave-one-out centers are independent of their own path given S, order.
    """
    n = len(forks)
    m = np.asarray(model, dtype=np.float64)
    roots = m[:n+1]
    diff = roots - (roots.sum()-roots)/n
    a = np.zeros((2*n+1, 32))
    a[0] = real - alpha*diff[0]
    a[1:n+1] = alpha*diff[1:, None]/n
    for r, k in enumerate(forks, 1):
        a[r, k] = alpha*(m[r]-m[r+n])/(2*n)
        a[r+n, k] = -a[r, k]
    return a


def future_features(out):
    d = resource_table(out['dwell']).sum(1)/UNIT
    residual = out['remaining']/7200
    return torch.cat((d, residual, d.amax(-1, keepdim=True),
                      d.sum(-1, keepdim=True)), -1)


class Values(nn.Module):
    """State cost baseline and conditional future cost after the current boundary."""
    def __init__(self):
        super().__init__()
        self.state = mlp(136*2+8*24+3, 64, 32)
        self.baseline = mlp(32, 32, 1)
        self.future = mlp(32+274, 64, 1)

    def forward(self, s, features, left):
        c = s['carry'].sum(1)
        qty = torch.log1p(c[:, :, 0]+c[:, :, 2])
        backlog = (c[:, :, 1]+c[:, :, 3])/7200
        history = s['history'].sum(2).log1p().flatten(1)
        u = self.state(torch.cat([qty, backlog, history, left[:, None]/8,
                            backlog.sum(1, keepdim=True), backlog.amax(1, keepdim=True)], 1))
        # At the last action 'future' consists exclusively of the settlement tail.
        base = nn.functional.softplus(self.baseline(u).squeeze(-1)) * left
        future = nn.functional.softplus(self.future(torch.cat([u, features], 1)).squeeze(-1))
        return base, future*left


def target_batch(results):
    return {k: tensor(np.stack([r[k] for r in results])) for k in results[0]
            if k != 'p3' and isinstance(results[0][k], np.ndarray)}


def activation(stored):
    """Pre-batch covariance estimate using only past real outcomes."""
    if len(stored) < 16:
        return 0.
    a, b = np.asarray(stored[-256:]).T
    # Estimate the coefficient for the exact score multipliers, regularizing
    # noisy early controls. Either sign is admissible.
    return float(np.clip(np.dot(a, b)/(np.dot(b, b)+1e-6)*.8, -2., 2.))


class Learner:
    def __init__(self, seed, rate=.003):
        torch.manual_seed(int(seed))
        self.actor = Actor177()
        self.model = Physical177()
        self.value = Values()
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=rate)
        self.physopt = torch.optim.Adam(self.model.parameters(), lr=.002)
        self.valopt = torch.optim.Adam(self.value.parameters(), lr=.003)
        self.samples = []
        self.step = 0

    def snapshot(self):
        names = ['actor','model','value','optimizer','physopt','valopt']
        return dict(step=self.step, samples=self.samples,
                    **{k:getattr(self,k).state_dict() for k in names})

    def restore(self, saved):
        self.step, self.samples = saved['step'], list(saved['samples'])
        for k in ['actor','model','value','optimizer','physopt','valopt']:
            getattr(self,k).load_state_dict(saved[k])

    @torch.no_grad()
    def draw(self, s, seed, left):
        path = self.actor.path(s, seed)
        x = tensor(path['x'])
        data = state_batch([s]*len(x))
        out = self.model(data, x)
        features = future_features(out)
        base, future = self.value(data, features, torch.full((len(x),),float(left)))
        cost = out['cost']/UNIT
        m = (cost+future).double().numpy()
        if not np.isfinite(m).all():
            raise ArithmeticError("nonfinite model return")
        return dict(s=s, seed=int(seed), left=left, path=path, m=m, value=float(base[0]),
                    features=features[0].clone(), future=float(future[0]),
                    pred=out['dwell'][0].clone().numpy(), costs=cost.numpy(),
                    od=out['od'][0].clone().numpy(), prob=out['p'][0].clone().numpy())

    def update(self, streams, phys_epochs=4, kl_limit=.08):
        # Each independent physical stream is collected with identical frozen nets.
        alpha = activation(self.samples)
        items = []
        for lane in streams:
            g = 0.
            for r in reversed(lane):
                g += float(r['y']['cost'])/UNIT
                r['return'] = g
            items.extend(lane)
        for i, lane in enumerate(streams):
            for k,r in enumerate(lane):
                other = [a[k]['return'] for j,a in enumerate(streams) if j != i]
                baseline = .5*(r['value']+np.mean(other)) if other else r['value']
                adv = r['return'] - baseline
                r['adv'] = adv
                r['co'] = coefficients(adv, r['m'], r['path']['forks'], alpha)
                self.samples.append((adv, r['m'][0]-np.mean(r['m'][1:5])))
        self.samples = self.samples[-256:]
        old = copy.deepcopy(self.actor).requires_grad_(False)
        params = list(self.actor.parameters())
        self.optimizer.zero_grad(set_to_none=True)
        replay = 0.
        for r in items:
            p = self.actor.path(r['s'], r['seed'], record=r['path'])
            replay = max(replay, float((p['lp'].detach()-r['path']['lp']).abs().max()))
            (p['lp']*tensor(r['co'])).sum().div(len(items)).backward()
        if replay > 1.e-5:
            raise ArithmeticError(f'pre-update replay changed {replay}')
        norm = float(torch.nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True))
        self.optimizer.step()
        # Backtrack the parameter displacement on the observed prefixes. No actions are edited.
        with torch.no_grad():
            start = list(old.parameters())
            jumps = [a-b for a,b in zip(params, start)]
            fraction = 1.
            for trial in range(9):
                for curr,initial,delta in zip(params,start,jumps):
                    curr.copy_(initial+fraction*delta)
                kl, change, signed = [], [], []
                for r in items:
                    p = self.actor.path(r['s'],r['seed'],record=r['path'],old=old)
                    kl.append(float(p['kl'][:5].sum(1).mean()))
                    delta = (p['lp']-r['path']['lp']).numpy()
                    change.append(float(delta[0].sum()))
                    for j,idx in enumerate(p['forks'],1):
                        dv = r['m'][j]-r['m'][j+4]
                        if dv and p['ids'][j,idx]!=p['ids'][j+4,idx]:
                            signed.append(float(np.sign(dv)*(delta[j+4,idx]-delta[j,idx])))
                if np.isfinite(kl).all() and np.mean(kl)<=kl_limit:
                    break
                if trial == 8:
                    self.actor.load_state_dict(old.state_dict())
                    raise ArithmeticError('joint KL outside trust region')
                fraction *= .5
        # Independent updates. None can change old behavior or the executed actions.
        s = state_batch([r['s'] for r in items])
        x = tensor(np.stack([r['path']['x'][0] for r in items]))
        y = target_batch([r['y'] for r in items])
        left = tensor([r['left'] for r in items])
        goal = tensor([r['return'] for r in items])
        after = goal - y['boundary_dwell'].sum(1)/UNIT
        feats = torch.stack([r['features'] for r in items])
        for _ in range(phys_epochs):
            self.physopt.zero_grad(set_to_none=True)
            pred = self.model(s,x)
            ls = self.model.loss(pred,y)
            loss = sum(ls.values())
            loss.backward()
            pn = torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.,error_if_nonfinite=True)
            self.physopt.step()
            self.valopt.zero_grad(set_to_none=True)
            baseline,future = self.value(s,feats,left)
            vl = (((baseline-goal)/left)**2+((future-after)/left)**2).mean()
            vl.backward()
            torch.nn.utils.clip_grad_norm_(self.value.parameters(),5.,error_if_nonfinite=True)
            self.valopt.step()
        self.step += 1
        return dict(alpha=alpha, next_alpha=activation(self.samples), replay=replay, norm=norm,
                    fraction=fraction, joint_kl=float(np.mean(kl)), max_kl=max(kl),
                    logp_delta_mean=float(np.mean(change)), paired_choices=len(signed),
                    paired_logodds=float(np.mean(signed)) if signed else None,
                    paired_up=int(np.sum(np.array(signed)>0)), phys_norm=float(pn),
                    loss={k:float(v.detach()) for k,v in ls.items()}, value_loss=float(vl.detach()),
                    delta_l2=float(torch.stack([v.square().sum() for v in jumps]).sum().sqrt())*fraction)
