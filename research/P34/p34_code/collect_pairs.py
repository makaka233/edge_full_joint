"""P34: predeclared, paired physical layout-value training data; no test-time search.

Collect full-matrix A/B physical net-Reward differences for the **same** frozen S,
request keys, and 4-window physical simulator.  Fixed proposal schedule cannot
adapt to the measured Reward, and no training/test demand overlaps.
"""
from __future__ import annotations
import argparse,hashlib,json,time,copy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,torch
from phase32.position_credit import initialize,physical_context,replay,save,BASE
from phase33.build_dataset import sample_layout,matrix_hex
from phase26.eval.run import world,unpack
from phase29.eval.study import key
from research.D_LEARNED.policy import decode_scores
from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok

def collect(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    learner=initialize(args.seed)
    random_actor=copy.deepcopy(learner.d).eval()
    p33=torch.load(args.p33_weights,map_location='cpu',weights_only=True)
    trained=copy.deepcopy(random_actor).eval();trained.load_state_dict(p33)
    ref=unpack(json.loads((BASE/'phase30/controls/observed_static.json').read_text())['layout'])
    rng=np.random.default_rng(native.key(args.seed,'P34-physical-proposals-v1'))
    original=native.ROOT
    t0=time.monotonic();records=[]
    try:
        with TemporaryDirectory() as td:
            with physical_context(learner,td,args.out):
                for case in args.cases:
                    _,env=world(key(case))
                    with torch.no_grad():
                        bases={'D0':decode_scores(env,random_actor(env).numpy()).matrix,
                               'P33':decode_scores(env,trained(env).numpy()).matrix,
                               'static224':ref}
                    base_cache={}
                    for i in range(args.pairs_per_case):
                        name=('D0','P33','static224')[i%3]
                        base=bases[name]
                        if name not in base_cache:
                            base_cache[name]=replay(learner,base,case,args.windows,args.seed)
                            save(args.out,f'base-{name}',base_cache[name])
                        a=base_cache[name]
                        proposal,moves=sample_layout(env,base,rng,index=i+1)
                        assert capacity_ok(proposal,env.spec,env.capacity)
                        b=replay(learner,proposal,case,args.windows,args.seed)
                        assert a['trace']==b['trace'],(case,args.seed,i,'REQUEST_MISMATCH')
                        save(args.out,f'candidate-{i:03d}',b)
                        row=dict(seed=args.seed,case=case,index=i+1,windows=args.windows,
                            proposal_source=name,base_hex=matrix_hex(base),candidate_hex=matrix_hex(proposal),
                            base_reward=a['reward'],candidate_reward=b['reward'],gain=b['reward']-a['reward'],
                            base_e2e=a['e2e_ms'],candidate_e2e=b['e2e_ms'],
                            holding_delta=b['holding']-a['holding'],switching_delta=b['switching']-a['switching'],
                            changed_cells=int((base!=proposal).sum()),replica_change=int(proposal.sum()-base.sum()),
                            moves=moves,censored_base=a['censored'],censored_candidate=b['censored'],
                            drops_base=a['drops'],drops_candidate=b['drops'],
                            request_trace_sha256=hashlib.sha256(repr(a['trace']).encode()).hexdigest(),
                            input_source='native_p30_unchanged')
                        records.append(row)
                        with (args.out/'pairs.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                        print('P34PAIR',args.seed,case,i+1,name,'changes',row['changed_cells'],
                             'gain',round(row['gain'],6),'wall',round(time.monotonic()-t0,2),flush=True)
    finally:
        native.ROOT=original
        (args.out/'receipt.json').write_text(json.dumps(dict(seed=args.seed,cases=args.cases,
            requested_pairs_per_case=args.pairs_per_case,completed_pairs=len(records),windows=args.windows,
            elapsed_seconds=time.monotonic()-t0,original_reward_unchanged=True,
            original_physics_unchanged=True,failed_and_partial_attempts_not_silently_filled=True),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--cases',nargs='+',type=int,required=True)
    p.add_argument('--pairs-per-case',type=int,default=6);p.add_argument('--windows',type=int,default=4)
    p.add_argument('--p33-weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    collect(p.parse_args())
