"""Resume a *completed* physical paired-policy-gradient prefix from exact saved returns.

Does not fabricate missing physical rewards or call physical simulation during updates.
It recomputes the policy score-function gradient with identical deterministic noise.
Only evaluation calls the native physical event engine.
"""
import argparse
import json
from contextlib import ExitStack,nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import outcome
from edge_joint import matched_service as native
from phase25.dt.policy import configure as configure_dt
from phase26.eval.run import world
from phase29.eval.study import key
from phase30.environment.profile import install_profile
from phase30.joint.run import FIXED_GUMBEL_SEED
from research.D_LEARNED.policy import decode_scores
from scripts import exp115_parallel
from phase31.paired_d import prepare, probe, BASE


def replay(prefix:Path, out:Path, seed:int, windows:int=4,lr:float=.012,sigma:float=.25):
    out.mkdir(parents=True,exist_ok=False)
    training=json.loads((prefix/'progress.json').read_text())
    learner=prepare(seed,out)
    model=learner.d
    original=model.original
    initial=original.cell_bias.detach().clone()
    for p in model.parameters():p.requires_grad_(False)
    original.cell_bias.requires_grad_(True)
    opt=torch.optim.Adam([original.cell_bias],lr=lr)
    rng=np.random.default_rng(native.key(seed,'P31-antithetic'))
    native.install('multi');torch.set_num_threads(1)
    report=[]
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        native.ROOT=Path(tmp)
        stack.enter_context(install_profile())
        stack.enter_context(patch.object(exp115_parallel,'plan_guard',lambda *_:nullcontext()))
        stack.enter_context(outcome.install(learner,train=False,out=out/'s_output'))
        g=outcome.scheduler_module.request_gumbels
        stack.enter_context(patch.object(outcome.scheduler_module,'request_gumbels',lambda seed,*more:g(FIXED_GUMBEL_SEED,*more)))
        for record in training:
            _,env=world(key(record['case']))
            mean=model(env).view(28,32)
            eps=torch.as_tensor(rng.normal(size=(28,32)),dtype=torch.float32)
            loss=-(float(record['gain_reward'])/(2*sigma))*(mean*eps).sum()
            opt.zero_grad(set_to_none=True);loss.backward()
            observed=float(original.cell_bias.grad.norm())
            assert abs(observed-record['raw_gradient'])<5e-5,(observed,record['raw_gradient'])
            torch.nn.utils.clip_grad_norm_([original.cell_bias],1.0)
            opt.step()
            with torch.no_grad(): original.cell_bias.copy_(torch.minimum(torch.maximum(original.cell_bias,initial-.25),initial+.25))
            report.append(dict(step=record['step'],gain=record['gain_reward'],raw_gradient_verified=True))
        for case in (986,987):
            _,env=world(key(case))
            with torch.no_grad():matrix=decode_scores(env,model(env).numpy()).matrix
            actual=probe(seed,case,windows,learner,matrix)
            print('REPLAY_HOLDOUT',seed,case,'reward',actual['reward'],'ms',actual['e2e_ms'],'copies',actual['replicas'],flush=True)
            (out/f'holdout-{case}.json').write_text(json.dumps(actual,indent=2,allow_nan=False)+'\n')
    (out/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    torch.save(model.state_dict(),out/'D_replayed_local.pt')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prefix',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--windows',type=int,default=4);v=a.parse_args();replay(v.prefix,v.out,v.seed,v.windows)
