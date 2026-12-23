"""On-policy graph actor-critic with conditional baselines and one-boundary credit."""
import torch
from torch.nn import functional as F

from training.deployment_feedback import PERIODS

AREA_LIMIT = 4_436_208_000.


def feedback(delta, area, period, stopped):
    """Keep the fixed episode objective. Failure ends the current episode."""
    if not (0 <= delta <= area <= AREA_LIMIT*(1+1e-8) and 1 <= period <= PERIODS):
        raise ValueError("invalid residence increment or period")
    missing = (PERIODS+1-period)/PERIODS
    return delta/AREA_LIMIT, (1-area/AREA_LIMIT+missing if stopped else 0.)



@torch.no_grad()
def returns(rewards, terminal, values, bootstrap, trace):
    target = torch.empty_like(rewards)
    future = bootstrap
    for t in reversed(range(len(rewards))):
        target[t] = rewards[t]+torch.where(terminal[t],0.,future)
        future = trace*target[t]+(1-trace)*values[t]
    return target


def objective(decisions,rows,bootstrap,cfg):
    values = torch.stack([d.values for d in decisions])
    rewards = torch.tensor([[r["reward"] for r in step] for step in rows])
    terminal = torch.tensor([[r["terminal"] for r in step] for step in rows])
    failure = torch.tensor([[float(r["risk"]) for r in step] for step in rows])
    if (failure.bool() & ~terminal).any():
        raise ValueError("stop must terminate its episode")
    # r = (r + F) - F, F is paid exactly once at the first risk stop.
    # Apply the same linear lambda return to both parts. Do not double-penalize.
    prob = values[...,1].sigmoid()
    risk_target = returns(failure,terminal,prob[:,:,0],bootstrap[:,1].sigmoid(),cfg["trace"])
    residual = returns(rewards+failure,terminal,values[:,:,0,0],bootstrap[:,0],cfg["trace"])
    risk_adv = risk_target[...,None]-prob.detach()
    adv = residual[...,None]-values[...,0].detach()-risk_adv
    lp = torch.stack([torch.cat([d.latent[:,None],d.quantity,d.location],1) for d in decisions])
    actor = -(adv*lp).sum(2).mean()
    risk_loss = F.binary_cross_entropy_with_logits(values[...,1],risk_target[...,None].expand_as(prob))
    critic = F.mse_loss(values[...,0],residual[...,None].expand_as(prob))+risk_loss
    labels = torch.tensor([[r["shared"] for r in step] for step in rows],dtype=torch.float32)
    auxiliary = F.mse_loss(torch.stack([d.shared for d in decisions]),labels)
    total = actor+cfg["value_weight"]*critic+cfg["auxiliary"]*auxiliary
    return total,adv,dict(risk_loss=risk_loss.item(),risk_adv_rms=risk_adv.square().mean().sqrt().item(),
                          value_loss=critic.item(),sharing_loss=auxiliary.item(),
                          quantity_adv_std=adv[:,:,1:23].std().item(),
                          location_adv_std=adv[:,:,23:].std().item())


class Learner:
    def __init__(self,online,cfg,seed):
        self.online = online
        self.opt = torch.optim.Adam(online.parameters(), lr=cfg["learning_rate"])
        self.cfg = cfg
        self.count = 0
        self.pending = {}
        self.parameters = tuple(online.parameters())

    def _credit(self,first,target):
        # Only a continuing lane may receive the next batch's actual TD error.
        for lane,(seed,t,scale,grads,previous_estimate) in self.pending.items():
            if (first[lane]["seed"],first[lane]["period"]) != (seed,t+1):
                raise ArithmeticError("broken episode boundary")
            for param,g in zip(self.parameters,grads,strict=True):
                if g is not None:
                    param.grad.add_(g,alpha=-scale*(float(target[lane])-previous_estimate))

    def update(self,records,future,final,future_context=None):
        decisions,steps = zip(*records)
        with torch.no_grad():
            x,_ = self.online.encode(future)
            if future_context is None:
                future_context = x.new_zeros((len(x),4))
            bootstrap = self.online.state_value(x,future_context)
        self.opt.zero_grad(set_to_none=True)
        loss,adv,stats = objective(decisions,steps,bootstrap,self.cfg)
        if not torch.isfinite(loss):
            raise ArithmeticError("invalid objective")
        rows = [r for step in steps for r in step]
        future_credit = {}
        if not final:
            last = decisions[-1]
            logp = last.latent+last.quantity.sum(1)+last.location.sum(1)
            for i,r in enumerate(steps[-1]):
                if not r["terminal"]:
                    grads = torch.autograd.grad(logp[i],self.parameters,retain_graph=True,allow_unused=True)
                    future_credit[i] = (r["seed"],r["period"],self.cfg["trace"]/len(rows),grads,
                                        float(bootstrap[i,0]-bootstrap[i,1].sigmoid()))
        loss.backward()
        start = decisions[0].values[:,0].detach()
        self._credit(steps[0],adv[0,:,0]+start[:,0]-start[:,1].sigmoid())
        stats["cross_batch"] = len(self.pending)
        self.pending = future_credit
        for name in ("count","location","capacity","query"):
            head = getattr(self.online.policy,name)
            stats[name+"_grad"] = head.weight.grad.norm().item()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters,self.cfg["max_grad_norm"],error_if_nonfinite=True)
        self.opt.step()
        if not all(torch.isfinite(p).all() for p in self.parameters):
            raise ArithmeticError("nonfinite weights")
        self.count += len(rows)
        return dict(**stats,grad=float(norm),processed_total=self.count,decisions=len(rows),
                    reward=sum(r["reward"] for r in rows)/len(rows),
                    risk=sum(r["risk"] for r in rows),settled=sum(r["settled"] for r in rows),
                    copies=sum(sum(r["copies"]) for r in rows)/len(rows),
                    single=sum(r["copies"].count(1) for r in rows)/len(rows),
                    residence_s=sum(r["delta"] for r in rows),arrivals=sum(r["arrivals"] for r in rows))
