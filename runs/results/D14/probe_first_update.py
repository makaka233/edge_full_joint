import ctypes as C,json,os,torch,numpy as np
from pathlib import Path
from unittest.mock import patch
from comparison.d09 import Physical,connect_continuous,full_state
from training.deployment import PlacementPPO
root=Path('runs/results/D14');lib=connect_continuous(C.CDLL(str((root/'build01/physical.dll').resolve())))
states=[torch.load(root/f'resume-{arm}/boundary-2.pt',weights_only=False) for arm in ('baseline','relational')]
h=lib.review_restore_training(os.fsencode(root/'resume-baseline/boundary-2.chk'));assert h
sim=Physical(lib,h);p=[];traces=[]
try:
 s=states[0];obs=full_state(sim,s['source'],s['ledger'],s['old'],s['period'],s['horizon'],relations=True)
 original=torch.distributions.Categorical
 for s in states:
  model=PlacementPPO(s['model_seed'],variant=s['variant']);model.actor.load_state_dict(s['actor']);model.generator.set_state(s['generator']);probs=[]
  def capture(*args,**kwargs):
   d=original(*args,**kwargs);probs.append(d.probs.detach().double().numpy());return d
  with torch.no_grad(),patch('torch.distributions.Categorical',side_effect=capture):x,t,_,_,_=model.actor.action(obs,model.generator)
  p.append(probs);traces.append(t)
 assert traces[0]==traces[1]
 result={'period':2,'same_state':True,'same_sampled_trace':True,'coverage_mean_total_variation':float(np.mean([.5*abs(a-b).sum() for a,b in zip(p[0][:28],p[1][:28])])),'maximum_token_total_variation':float(max(.5*abs(a-b).sum() for a,b in zip(*p))),'first_extra_stop_probabilities':[float(q[28][-1]) for q in p]}
 (root/'first_update_probabilities.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(result)
finally:sim.close()
