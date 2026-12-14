"""Network resources, service paths and observations for D and T."""
from dataclasses import dataclass

import numpy as np
import torch

from .demand import H, REGIONS, PHASE
from .environment import Runner
from .reward import RAM_STAGE, SSD_STAGE, RAM_NODE, SSD_NODE, footprint, holding_cost, switch_cost
from .native.inputs import ENVIRONMENT, SERVICES as SERVICE_CONFIG

P = {key: ENVIRONMENT[key] for key in ('cpu', 'edges')}
P.update({key: SERVICE_CONFIG[key] for key in ('work', 'input', 'services')})
TERMINAL_BYTES = SERVICE_CONFIG['terminal_output_bytes']
CPU=np.asarray(P['cpu'],float);WORK=np.asarray(P['work'],float)
INPUT=np.asarray(P['input'],float)
SERVICES=P['services']
STAGE_SERVICE=np.zeros(28,dtype=int)
OUT=np.empty(28,float)
for ss,c in enumerate(SERVICES):
 for i,k in enumerate(c):
  STAGE_SERVICE[k]=ss
  OUT[k]=INPUT[c[i+1]] if i<len(c)-1 else TERMINAL_BYTES[ss]*8e-6
RAMSSD_STAGE=np.column_stack((RAM_STAGE,SSD_STAGE))
RAMSSD_NODE=np.column_stack((RAM_NODE,SSD_NODE))
REG_ONE=np.eye(4)[REGIONS]
PATHS,LINK_BW=Runner.physical_routes()


@dataclass(frozen=True)
class PlacementState:
    # No demand object, random state, request cache or future observation.
    counts: torch.Tensor
    old: torch.Tensor
    cpu: torch.Tensor
    inflight: torch.Tensor
    wired: torch.Tensor
    phase: torch.Tensor


def placement_state(runner, old, demand):
    """D01 boundary input. Missing history is absent, never a fake zero day."""
    t = demand.macro_time
    if runner.time != t or t != (demand.period-1)*H:
        raise ValueError("D observation requires an aligned physical boundary")
    if len(demand.history) != min(demand.period-1, 84):
        raise ValueError("Missing or unclosed history")
    old = np.asarray(old)
    if old.shape != (28, 32) or old.dtype != bool:
        raise ValueError("Expected binary layout")
    if (t == 0 and old.any()) or (t > 0 and not np.array_equal(old, runner.read_layout())):
        raise ValueError("Layout does not match the decision boundary")
    history = np.asarray(demand.history) if demand.history else np.zeros((0, 32, 10))
    if history.shape != (len(demand.history), 32, 10):
        raise ValueError("Expected closed AP by service histories")
    cpu, flight, wired = runner.physical_snapshot()
    angle = 2*np.pi*t/86400.
    obs = [torch.tensor(x, dtype=torch.float32) for x in (history, old, cpu, flight, wired)]
    if any(not torch.isfinite(x).all() or (x < 0).any() for x in obs):
        raise ValueError("Invalid D observations")
    return PlacementState(*obs, torch.tensor([np.sin(angle), np.cos(angle)], dtype=torch.float32))

def placement_features(old,demand):
    """19 placement channels and 20 history features in evolving mode."""
    x=np.asarray(old,float);node=demand.node_demand((demand.period-1)*H,demand.period*H)
    stage=node[:,STAGE_SERVICE].T
    rg=stage@REG_ONE
    util=x.T@RAMSSD_STAGE/RAMSSD_NODE
    cols=[]
    for arr,div in ((WORK,2),(INPUT,4),(OUT,4),(RAM_STAGE,60),(SSD_STAGE,500)):
        cols.append(np.broadcast_to(arr[:,None]/div,(28,32)))
    for arr,div in ((CPU,20),(RAM_NODE,240),(SSD_NODE,1600)):
        cols.append(np.broadcast_to(arr[None,:]/div,(28,32)))
    cols.extend([stage/1.5,
      np.broadcast_to(stage.sum(1)[:,None]/8,(28,32)),
      rg@REG_ONE.T/4,x,
      np.broadcast_to(x.mean(1)[:,None],(28,32)),
      np.broadcast_to(x.mean(0)[None,:],(28,32)),
      np.broadcast_to(util[None,:,0],(28,32)),
      np.broadcast_to(util[None,:,1],(28,32)),
      np.broadcast_to(node.sum(0)[STAGE_SERVICE,None]/8,(28,32)),
      np.broadcast_to(node.sum(1)[None,:]/3,(28,32)),
      np.full((28,32),node.sum()/40)])
    assert len(cols)==19
    cols.extend([np.full((28,32),v) for v in demand.plan.summary(demand.period)])
    result=torch.tensor(np.stack(cols,axis=-1),dtype=torch.float32)
    assert result.shape==(28,32,39) and bool(torch.isfinite(result).all())
    return result

def slog(x):
    x=np.asarray(x,dtype=float)
    return np.sign(x)*np.log1p(np.abs(x))

def compact(x):
    raw=np.sign(x)*np.expm1(np.abs(x))
    stages=raw[92:372].reshape(28,10);nodes=raw[372:660].reshape(32,9);links=raw[660:]
    q4=lambda a:np.quantile(a,[.5,.9,.99,1])
    q3=lambda a:np.asarray([np.mean(a),np.quantile(a,.9),np.max(a)])
    z=np.r_[raw[:12],q4(stages[:,4]),q4(stages[:,5]),q4(stages[:,5]-stages[:,4]),
             q3(nodes[:,1]),q3(nodes[:,2]),q3(nodes[:,2]-nodes[:,1]),q3(nodes[:,3]),
             q3(links),q3(stages[:,7]-stages[:,6]),q3(stages[:,8]),
             stages[:,:2].sum(0),stages[:,9].max()]
    assert len(z)==48 and np.isfinite(z).all()
    return slog(z).astype(np.float32)

def timing_observation(runner,old,new,demand,previous,anchor,changed,executed):
    """Original source T feature calculation, not an invented 74D surrogate."""
    old=np.asarray(old,bool);new=np.asarray(new,bool)
    p=demand.period  # Original 1-indexed macro period
    node_demand=demand.node_demand((p-1)*H,p*H)
    prev=node_demand if previous is None else np.asarray(previous)
    anc=node_demand if anchor is None else np.asarray(anchor)
    stage_work=node_demand.sum(0)[STAGE_SERVICE]*WORK
    cpu_work,inflight_work,wired_work=runner.physical_snapshot()
    joint=np.zeros((4,10));np.add.at(joint,REGIONS,node_demand)
    joint_prev=np.zeros((4,10));np.add.at(joint_prev,REGIONS,prev)
    def layout(m):
        pressure=stage_work/(m@CPU)
        share=(stage_work/np.maximum(m.sum(1),1))@m/CPU
        paths=np.array([np.dot(node_demand[:,STAGE_SERVICE[k]],PATHS[:,m[k]].min(1)) /
                        max(node_demand[:,STAGE_SERVICE[k]].sum(),1.e-12)*INPUT[k] for k in range(28)])
        return pressure,share,paths,(m.T@RAMSSD_STAGE)/RAMSSD_NODE
    po,no,ro,uo=layout(old);pn,nn,rn,un=layout(new)
    added=footprint(new&~old);removed=footprint(old&~new)
    switch=switch_cost(old,new);ho=holding_cost(old);hn=holding_cost(new)
    scalar=np.asarray([node_demand.sum(),np.abs(node_demand-prev).sum(),
        np.abs(node_demand-anc).sum(),p-changed,p-executed,
        np.count_nonzero(new!=old),added,removed,switch,ho,hn,runner.active()])
    stages=np.stack([old.sum(1),new.sum(1),old@CPU,new@CPU,po,pn,ro,rn,
                     cpu_work.sum(1),inflight_work.sum(1)],axis=1)
    nodes=np.column_stack([CPU,no,nn,cpu_work.sum(0)/CPU,inflight_work.sum(0)/CPU,uo,un])
    links=wired_work/LINK_BW
    full=np.r_[slog(scalar),slog(joint).ravel(),slog(joint-joint_prev).ravel(),
               slog(stages).ravel(),slog(nodes).ravel(),slog(links)]
    assert full.shape==(764,)
    last=runner.macro_detail(p-2) if p>1 else None
    stats=[0.,0.,0.] if last is None else list(last)
    phase=2*np.pi*demand.macro_time/86400.
    elapsed=(p-1)%168
    remaining=1. if p>1 and elapsed==0 else (168.-elapsed)/167.
    obs=np.r_[compact(full),np.sin(phase),np.cos(phase),slog(stats),
              demand.plan.summary(p),remaining].astype(np.float32)
    if obs.shape!=(74,) or not np.isfinite(obs).all():
        raise RuntimeError('P8 T observation is not the original source 74D contract')
    return obs
