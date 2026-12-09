import json,sys,torch,numpy as np
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
from edge_joint import matched_service as native
from phase25.dt.policy import configure as configure_dt
from research.FRAMEWORK_CONTINUITY import joint
from research.D_LEARNED.policy import decode_scores
from phase26.eval.run import world
from phase29.eval.study import key
from phase30.environment.profile import install_profile
from scripts import exp115_parallel
base=Path(__file__).resolve().parents[1]
native.install('multi');torch.set_num_threads(1)
for s in (20261113,20261117):
 model=joint.init(s);configure_dt(model)
 cp=torch.load(base/f'phase30/joint/raw/{s}/train0/checkpoint-0.pt',map_location='cpu',weights_only=True)
 end=torch.load(f'/mnt/data/P32_train{s%100}/last_D_local.pt',map_location='cpu',weights_only=True)
 with install_profile(),patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()):
  for case in (982,983,994,995):
   _,env=world(key(case))
   model.d.load_state_dict(cp['D']);model.d.eval()
   with torch.no_grad():start=decode_scores(env,model.d(env).numpy()).matrix
   model.d.load_state_dict(end)
   with torch.no_grad():finish=decode_scores(env,model.d(env).numpy()).matrix
   added=np.argwhere(~start&finish);removed=np.argwhere(start&~finish)
   diffs=finish.sum(axis=1)-start.sum(axis=1)
   print('D_DIFF',s,case,'start',int(start.sum()),'final',int(finish.sum()),'added',len(added),'removed',len(removed),'stage_count_changes',dict((int(i),int(diffs[i])) for i in np.flatnonzero(diffs)),'same_count_relocations',sum((np.any((~start&finish)[k]) and np.any((start&~finish)[k])) for k in range(28)),'added_locs',added.tolist(),'removed_locs',removed.tolist(),flush=True)