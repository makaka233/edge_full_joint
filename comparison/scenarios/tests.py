"""Additional no-GS inference and external-source checkpoint checks."""
from pathlib import Path
import numpy as np
import torch
from copy import deepcopy
from edge_joint import runtime as core,physical_checkpoint as physical,timing_physics
from edge_d._engine.edge_rl.physics import Request
from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from comparison.readonly_evaluation import load_frozen,SchedulingAudit,ReadOnlyLearners
from .worker import AuditedScheduler,Decisions
from .environment import WorldFactory,DEFAULTS
from . import state_io


def run(root,p):
    torch.set_num_threads(1);records=[]
    for seed in p['seeds']:
        folder=root/f'zero/serialization/{seed}';folder.mkdir(parents=True,exist_ok=True)
        L,_=load_frozen(p,seed,folder);before=core.digest_state(L.state())
        core.world=WorldFactory(folder,DEFAULTS)
        audit=SchedulingAudit('proposed');audit.records=Decisions();proxy=ReadOnlyLearners(L,audit)
        proxy.s=AuditedScheduler(L.s,audit)
        state=physical.initial(p,proxy,p['cases'][str(seed)]);env=state['e']
        sim=timing_physics.ForkableMeasuredSimulator(env,state['prepared']['candidate'],None,0,L.s.version,False,observe_placement=True)
        rng=np.random.default_rng(7);shadow=deepcopy(rng)
        original=OriginalS.scheduler(L.s,shadow,0);wrapper=proxy.s.scheduler(rng,0)
        i=0
        for service,chain in enumerate(sim.c.services):
            for stage_index,stage in enumerate(chain):
                request=Request(i,Arrival(0.,0,0,service),index=stage_index,source=0);i+=1
                obs,mask=sim.observation(request);audit.current=(sim,request);audit.next_stage[request.id]=stage_index
                assert wrapper(obs,mask)==original(obs,mask)
                audit.current=None
        state['sim']=sim;state_io.save(folder/'state.pkl',state,p,L)
        loaded=state_io.load(folder/'state.pkl',p,L)
        assert physical.identity(loaded)==physical.identity(state)
        assert loaded['L'].original is L and loaded['L'].s.original is L.s
        assert core.digest_state(L.state())==before and sim.now==0 and sim.events==0
        records.append(dict(seed=seed,passed=True,stages=i,checkpoint_bytes=(folder/'state.pkl').stat().st_size,
             mature_weights_referenced_not_duplicated=True,physical_gs=0,gradients=0,state_sha256=before))
    core.write(root/'runtime_zero.json',dict(passed=True,records=records));return records
