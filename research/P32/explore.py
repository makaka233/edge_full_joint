from contextlib import nullcontext
from unittest.mock import patch
from dataclasses import replace
import json, numpy as np, torch
from edge_joint import matched_service as native
from research.FRAMEWORK_CONTINUITY import joint
from research.D_LEARNED.policy import decode_scores
from phase25.dt.policy import configure as configure_dt
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from phase30.environment.profile import install_profile
from scripts import exp115_parallel
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
native.install('multi');torch.set_num_threads(1)
with install_profile(),patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()):
 for case in (982,983,986):
  ck,env=world(key(case)); static=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
  for seed in (20261113,20261117):
   l=joint.init(seed);configure_dt(l)
   cp=torch.load(BASE/f'phase30/joint/raw/{seed}/train0/checkpoint-0.pt',weights_only=True,map_location='cpu')
   l.d.load_state_dict(cp['D'])
   with torch.no_grad(): scores=l.d(env).numpy()
   d=decode_scores(env,scores).matrix
   for nm,m in [('D0',d),('static224',static)]:
    used=m.T@env.spec
    stages=env.w.stage_service
    demand=env.w.node_demand();pop=demand.sum(0)[stages]
    exec_time=(env.w.stage_node_work / env.w.nodes[None,:,0])
    options=[]
    for k in range(28):
     for src in np.flatnonzero(m[k]):
      for dst in np.flatnonzero(~m[k]):
       if np.any(used[dst]+env.spec[k]>env.capacity[dst]+1e-8):continue
       # relative difference in per-stage direct execution time: strong negative is better
       gap=float(exec_time[k,dst]-exec_time[k,src]);
       options.append((gap,int(k),int(src),int(dst),float(pop[k])))
    options.sort()
    print('case',case,'seed',seed,nm,'reps',int(m.sum()),'legal_moves',len(options),'most negative',options[:3], 'median',options[len(options)//2] if options else '',flush=True)