"""EXP123 typed message-passing deployment value; original physics is read only.

J0 has independent identically initialized graph encoders for V and Q. J1 shares
that encoder. Both see identical physical information. V never reads a candidate;
this is essential when it is subtracted from a Gaussian D score-function return.
The representation is a finite summary, not a claim of exact Markov sufficiency.
"""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from edge_joint.placement_state import capture_resources

NODE_DIM, STAGE_DIM, RELATION_DIM, GLOBAL_DIM = 28, 20, 8, 30


def extract_state(e, sim, period, horizon=168):
    """Snapshot revealed demand, job work and known user plans, without advancing.

No sampled future request or not-yet-known completion enters these features.
CPU remaining work is projected to sim.now using already assigned rates; no
resource settlement, pressure refresh or random generator is called.
"""
    w = e.w
    live = capture_resources(e, sim)
    demand = np.asarray(w.node_demand(), dtype=float)
    old = np.asarray(sim.deployment if sim is not None else e.old, dtype=float)
    cpu = np.asarray(w.nodes[:, 0], dtype=float)
    work2 = np.zeros((e.K, e.N)); workmax = np.zeros_like(work2)
    if sim is not None:
        for n, resource in enumerate(sim.cpu):
            for job in resource.jobs.values():
                remaining = max(0., job.remaining-job.rate*(sim.now-resource.last)) / cpu[n]
                work2[job.stage_id, n] += remaining**2
                workmax[job.stage_id, n] = max(workmax[job.stage_id, n], remaining)
    wireless_work = np.zeros(e.N) if sim is None else np.array([r.outstanding()/r.capacity for r in sim.wireless])
    wireless_jobs = np.zeros(e.N) if sim is None else np.array([len(r.jobs) for r in sim.wireless])
    node = np.concatenate((
        np.asarray(w.nodes[:, :4]) / np.array([20., 24., 160., 100.]),
        (old.T @ e.spec) / e.capacity,
        np.stack((np.log1p(live.cpu_work.sum(0)/cpu), np.log1p(live.cpu_jobs.sum(0)),
                  np.log1p(live.inflight_work.sum(0)/cpu), np.log1p(live.inflight_jobs.sum(0)),
                  np.log1p(work2.sum(0)), np.log1p(workmax.max(0)),
                  np.log1p(wireless_work), np.log1p(wireless_jobs)), axis=1),
        np.eye(4)[w.regions], demand/3.), axis=1)
    service = np.asarray(w.stage_service, dtype=int)
    position = np.zeros(e.K); serial = []
    for chain in e.c.services:
        for i, k in enumerate(chain):position[k] = i/max(1, len(chain)-1)
        serial.extend(zip(chain, chain[1:]))
    stage_rate = demand.sum(0)[service]
    stage = np.concatenate((np.asarray(w.stages[:, :5])/np.array([2.,4.,4.,6.,50.]),
        np.eye(10)[service], position[:,None], (stage_rate/8.)[:,None],
        np.log1p(live.cpu_jobs.sum(1))[:,None], np.log1p(live.inflight_jobs.sum(1))[:,None],
        np.log1p((live.cpu_work/cpu).max(1))[:,None]), axis=1)
    relation = np.stack((old, np.log1p(live.cpu_work/cpu), np.log1p(live.cpu_jobs),
        np.log1p(live.inflight_work/cpu), np.log1p(live.inflight_jobs),
        demand[:,service].T/1.5, np.log1p(work2), np.log1p(workmax)), axis=-1)
    links = np.asarray(w.directed)
    link_jobs = np.zeros(len(links)) if sim is None else np.array([len(r.jobs) for r in sim.wired])
    link = np.stack((np.log1p(links[:,2]), np.log1p(live.wired_work/links[:,2]), np.log1p(link_jobs)), axis=1)
    now = 0. if sim is None else float(sim.now)
    prior = [] if sim is None else [r for r in sim.requests if (period-2)*24 <= r.arrival.time < (period-1)*24]
    deadline = (period-1)*24+8.
    completed = [r for r in prior if r.finish is not None and r.finish <= now]
    # Known sojourn accrued by each prior request, capped at its score deadline.
    accrued = sum(max(0., min(now, deadline, r.finish if r.finish is not None else now)-r.arrival.time) for r in prior)
    completed_sum = sum(r.finish-r.arrival.time for r in completed)
    ages = [] if sim is None else [max(0.,now-r.arrival.time) for r in sim.requests if r.finish is None]
    phase = float(w.macro_time)/86400*2*math.pi
    global_features = np.r_[w.user_plan.summary(w.plan_period),
        (horizon-period+1)/horizon, math.sin(phase), math.cos(phase),
        np.log1p(len(ages)), np.log1p(len(prior)), np.log1p(len(prior)-len(completed)),
        np.log1p(accrued), np.log1p(completed_sum), max(0.,deadline-now)/24.,
        np.log1p(max(ages,default=0.))]
    result = dict(node=node, stage=stage, relation=relation, link=link,
        link_index=links[:,:2].astype(np.int64).T,
        serial_index=np.asarray(serial,dtype=np.int64).reshape(-1,2).T,
        global_features=global_features, stage_spec=np.asarray(e.spec), capacity=np.asarray(e.capacity))
    for name,value in result.items():
        result[name] = torch.tensor(value, dtype=torch.long if name.endswith('_index') else torch.float32)
        if not torch.isfinite(result[name]).all():raise ValueError('Nonfinite revealed state: '+name)
    assert result['node'].shape == (e.N,NODE_DIM)
    assert result['stage'].shape == (e.K,STAGE_DIM)
    assert result['relation'].shape == (e.K,e.N,RELATION_DIM)
    assert result['global_features'].shape == (GLOBAL_DIM,)
    return result


graph_state = extract_state


def _aggregate(messages, destinations, count):
    out = messages.new_zeros((count,messages.shape[-1]))
    out.index_add_(0,destinations,messages)
    denom = messages.new_zeros(count)
    denom.index_add_(0,destinations,torch.ones_like(destinations,dtype=messages.dtype))
    return out / denom.clamp_min(1.)[:,None]


class RelationalEncoder(nn.Module):
    """Two rounds of directed physical/serial and bipartite message passing."""
    def __init__(self, hidden=24):
        super().__init__(); self.hidden=hidden
        self.node = nn.Linear(NODE_DIM+3,hidden)
        self.stage = nn.Linear(STAGE_DIM,hidden)
        self.relation = nn.Linear(RELATION_DIM+2,hidden)
        self.global_encoder = nn.Linear(GLOBAL_DIM,hidden)
        self.link_message = nn.ModuleList([nn.Linear(hidden+3,hidden) for _ in range(2)])
        self.forward_serial = nn.ModuleList([nn.Linear(hidden,hidden) for _ in range(2)])
        self.backward_serial = nn.ModuleList([nn.Linear(hidden,hidden) for _ in range(2)])
        self.pair_message = nn.ModuleList([nn.Linear(hidden*3,hidden) for _ in range(2)])
        self.node_update = nn.ModuleList([nn.Linear(hidden*3,hidden) for _ in range(2)])
        self.stage_update = nn.ModuleList([nn.Linear(hidden*4,hidden) for _ in range(2)])
        self.output = nn.Sequential(nn.Linear(hidden*6,hidden*2),nn.Tanh())

    def forward(self, state, candidate=None):
        n,k = state['node'].shape[0],state['stage'].shape[0]
        known = float(candidate is not None)
        x = state['node'].new_zeros((k,n)) if candidate is None else torch.as_tensor(candidate,dtype=state['node'].dtype,device=state['node'].device)
        if x.shape != (k,n) or not torch.isfinite(x).all():raise ValueError('Candidate shape/values invalid')
        used = (x.T @ state['stage_spec']) / state['capacity']
        node=torch.tanh(self.node(torch.cat((state['node'],used,used.new_full((n,1),known)),dim=-1)))
        stage=torch.tanh(self.stage(state['stage']))
        rel=torch.tanh(self.relation(torch.cat((state['relation'],x[...,None],x.new_full((k,n,1),known)),dim=-1)))
        src,dst=state['link_index']; pre,post=state['serial_index']
        for i in range(2):
            wire=_aggregate(torch.tanh(self.link_message[i](torch.cat((node[src],state['link']),dim=-1))),dst,n)
            before=_aggregate(torch.tanh(self.forward_serial[i](stage[pre])),post,k)
            after=_aggregate(torch.tanh(self.backward_serial[i](stage[post])),pre,k)
            pair=torch.tanh(self.pair_message[i](torch.cat((
                stage[:,None,:].expand(k,n,-1),node[None,:,:].expand(k,n,-1),rel),dim=-1)))
            node=torch.tanh(self.node_update[i](torch.cat((node,wire,pair.mean(0)),dim=-1)))
            stage=torch.tanh(self.stage_update[i](torch.cat((stage,before,after,pair.mean(1)),dim=-1)))
        glob=torch.tanh(self.global_encoder(state['global_features']))
        return self.output(torch.cat((node.mean(0),node.amax(0),stage.mean(0),stage.amax(0),rel.mean((0,1)),glob)))


class GraphValue(nn.Module):
    def __init__(self, arm='J0', seed=0, hidden=24):
        super().__init__()
        if arm not in ('J0','J1'):raise ValueError(arm)
        self.arm=arm;self.hidden=hidden
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.q_encoder=RelationalEncoder(hidden)
            self.v_head=nn.Linear(hidden*2,1)
            self.q_head=nn.Linear(hidden*2,2)
        # Independent but bit-identical initial encoders make sharing the contrast.
        self.v_encoder=deepcopy(self.q_encoder) if arm=='J0' else None

    def value(self,state):
        encoder=self.q_encoder if self.v_encoder is None else self.v_encoder
        return self.v_head(encoder(state,None)).squeeze(-1)

    def q_values(self,state,candidate):return self.q_head(self.q_encoder(state,candidate))

    def forward(self,state,candidate):return self.value(state),self.q_values(state,candidate)

    def parameter_count(self):return sum(p.numel() for p in self.parameters())

    def optimizer_parameters(self):return list(self.parameters())


class JointValue:
    """Single critic optimizer, fresh externally-targeted samples, no replay."""
    def __init__(self, seed, arm='J0', hidden=24, learning_rate=.001, tau=.01):
        self.online=GraphValue(arm,seed,hidden)
        self.target=deepcopy(self.online).requires_grad_(False)
        self.optimizer=torch.optim.Adam(self.online.optimizer_parameters(),lr=learning_rate)
        self.updates=0;self.samples=0;self.tau=float(tau)
        ids=[id(p) for group in self.optimizer.param_groups for p in group['params']]
        assert len(ids)==len(set(ids))

    @torch.no_grad()
    def value(self,state,target=False):
        return float((self.target if target else self.online).value(state))

    @torch.no_grad()
    def q_values(self,state,candidate,target=False):
        return (self.target if target else self.online).q_values(state,candidate).cpu().numpy()

    def update(self,batch):
        if not batch:raise ValueError('No fresh critic data')
        if len({id(t) for t in batch})!=len(batch):raise ValueError('Repeated sample object in fresh batch')
        before=torch.cat([p.detach().flatten().clone() for p in self.online.parameters()])
        vals=[];qs=[];targets=[]
        for transition in batch:
            v,q=self.online(transition['state'],transition['candidate'])
            vals.append(v);qs.append(q[int(transition['action'])]);targets.append(float(transition['target']))
        vals=torch.stack(vals);qs=torch.stack(qs);targets=vals.new_tensor(targets)
        if not torch.isfinite(targets).all():raise ValueError('Nonfinite physical return target')
        vloss=F.smooth_l1_loss(vals,targets);qloss=F.smooth_l1_loss(qs,targets)
        loss=(vloss+qloss)/2
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.)
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite critic gradient')
        self.optimizer.step()
        with torch.no_grad():
            for dest,source in zip(self.target.parameters(),self.online.parameters()):dest.lerp_(source,self.tau)
        self.updates+=1;self.samples+=len(batch)
        after=torch.cat([p.detach().flatten() for p in self.online.parameters()])
        return dict(loss=float(loss.detach()),value_loss=float(vloss.detach()),q_loss=float(qloss.detach()),
            gradnorm=float(norm),parameter_delta=float(torch.linalg.vector_norm(after-before)),
            value_MAE=float((vals-targets).abs().mean().detach()),q_MAE=float((qs-targets).abs().mean().detach()),
            actual_samples=len(batch),updates=self.updates,total_samples=self.samples)

    def state(self):
        return deepcopy(dict(arm=self.online.arm,hidden=self.online.hidden,online=self.online.state_dict(),
            target=self.target.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,samples=self.samples,tau=self.tau))

    def restore(self,z):
        assert z['arm']==self.online.arm and z['hidden']==self.online.hidden
        self.online.load_state_dict(z['online']);self.target.load_state_dict(z['target'])
        self.optimizer.load_state_dict(z['optimizer']);self.updates=z['updates'];self.samples=z['samples'];self.tau=z['tau']
