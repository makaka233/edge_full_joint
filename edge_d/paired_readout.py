"""Cold-state D readout with a four-coordinate Gaussian policy."""
import math
import torch
from torch import nn


def _qr(x):
    q,r = torch.linalg.qr(x)
    if not torch.isfinite(r).all() or r.diag().abs().min()<1e-10:
        raise ValueError('Rank-deficient probe')
    return q*r.diag().sign()


def physical_basis(state):
    seconds = state.pairs[:,:,0].double()
    if seconds.shape != (28,32) or not torch.all(seconds>0):
        raise ValueError('Invalid stage-host times')
    t = seconds.log()
    within = t-t.mean(1,keepdim=True)
    common = within.mean(0,keepdim=True)
    interaction = within-common
    cols = [common.expand_as(t),interaction]
    for flow in state.stages.vertices[:,3:5].double().T:
        z = flow[:,None]*interaction
        cols.append(z-z.mean(0,keepdim=True))
    return _qr(torch.stack([x.flatten() for x in cols],1))


def probes(keys):
    """Gaussian marginals. Orthogonal pairs share orientation, not length."""
    if len(set(keys))!=8 or len(keys)!=8:
        raise ValueError('Eight distinct keys required')
    a = torch.stack([torch.randn(4,dtype=torch.double,generator=torch.Generator().manual_seed(k))
                     for k in keys])
    u = _qr(a[:4].T).T*a[4:].norm(dim=1,keepdim=True)
    return torch.stack([u,-u],1).flatten(0,1)


class PairedReadout(nn.Module):
    def __init__(self, base, state, sigma):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer('basis',physical_basis(state))
        self.register_buffer('radius',torch.tensor(sigma*math.sqrt(896/4),dtype=torch.double))
        self.a = nn.Parameter(torch.zeros(4,dtype=torch.double))

    def scores(self,state,noise=None):
        # This prototype supports the registered city, with no prior deployment.
        if not torch.equal(physical_basis(state),self.basis) or state.pairs[:,:,3:].count_nonzero():
            raise ValueError('Readout expects the registered cold state')
        alpha = self.a if noise is None else self.a+noise
        return self.base.scores(state).double()+(self.radius*(self.basis@alpha)).reshape(28,32)

    def ascend(self,u,rewards):
        """Score the complete four-vector, not the 896 entries of a singular law."""
        y = torch.as_tensor(rewards,dtype=torch.double)
        if (y.shape!=(8,) or not torch.isfinite(y).all() or u.shape!=(8,4)
                or not torch.isfinite(u).all() or not torch.equal(u[::2],-u[1::2])):
            raise ValueError('Incomplete antithetic batch')
        diff = y[::2]-y[1::2]
        g = diff@u[::2]/8
        old = self.a.detach().clone()
        coord = old+u
        logp = (-.5*(coord-self.a).square()-.5*math.log(2*math.pi)).sum(1)
        check, = torch.autograd.grad(y@logp/8,self.a)
        torch.testing.assert_close(g,check,atol=1e-11,rtol=1e-10)
        norm = g.norm()
        with torch.no_grad():
            if norm>0:
                self.a.add_(g/norm)
            kl = .5*(self.a-old).square().sum().item()
        if not math.isfinite(kl) or kl>.5+1e-12:
            raise ValueError('Invalid trust step')
        return dict(gradient=g.tolist(),raw_gradient_norm=norm.item(),latent_kl=kl,
                    max_direction_error=float((g-check).abs().max()),differences=diff.tolist(),
                    before=old.tolist(),after=self.a.tolist(),probes=u.tolist())
