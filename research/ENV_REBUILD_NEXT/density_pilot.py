"""Frozen physical density pilot. Requires 704-GS model weights in the local history.
Uses the existing ENV_REBUILD_AUDIT physical runner with unchanged Reward and physics.
Removing replicas is a diagnostic intervention, not an RL quota or hard mask.
"""
import argparse
import json
from pathlib import Path

def reduce_by_actor_score(bits, scores, drop_each):
    import numpy as np
    x=np.asarray(bits,dtype=bool).copy()
    s=np.asarray(scores,dtype=float)
    if x.shape!=(28,32) or s.size!=896 or drop_each<0:
        raise ValueError("Invalid 28x32 matrix or scores")
    s=s.reshape(x.shape)
    for stage in range(28):
        active=np.flatnonzero(x[stage])
        ordered=sorted(active.tolist(),key=lambda n:(s[stage,n],n))
        for node in ordered[:min(drop_each,len(ordered)-1)]:
            x[stage,node]=False
    assert x.any(1).all() and np.all(~x|bits)
    return x

def run_pilot(args):
    import numpy as np
    from research.ENV_REBUILD_AUDIT.physical import run,matrix,save
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    registration=dict(base_commit="33e406355638a50b787c9523c8ed84a10ee8d32b",
        kind="FROZEN_PHYSICAL_DENSITY_INTERVENTION",seeds=args.seeds,
        demands=args.indices,windows=args.windows,drop_levels=args.levels,
        d_gs=704,s_gs=704,no_new_training=True,
        selection="Remove lowest D704 mean-score active cells, keeping other cells")
    record=out/"registration.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8"))!=registration:
            raise ValueError("Registration differs. Use a new output directory.")
    else:save(record,registration)
    rows=[];failures=[]
    for seed in args.seeds:
        for index in args.indices:
            base=dict(seed=seed,demand=20261220,index=index,windows=args.windows,
                policy="keep",sgs=704,dgs=704,name=f"{seed}_{index}_density00_{args.windows}")
            try:
                receipt=run(base,args.history.resolve(),out/base["name"])
                original=json.loads((out/base["name"]/"layout.json").read_text(encoding="utf-8"))
                info=json.loads((out/base["name"]/"policy_diagnostics.json").read_text(encoding="utf-8"))
                bits=matrix(original["matrix"]);scores=np.asarray(info["opening_mean_scores"],dtype=float)
                for level in args.levels:
                    x=bits if level==0 else reduce_by_actor_score(bits,scores,level)
                    if level==0:
                        target_receipt=receipt; task=base
                    else:
                        packed=np.packbits(x.reshape(-1)).tobytes().hex()
                        task={**base,"name":f"{seed}_{index}_density{level:02}_{args.windows}","matrix":packed}
                        target_receipt=run(task,args.history.resolve(),out/task["name"])
                    if target_receipt["external_hashes"]!=receipt["external_hashes"]:
                        raise AssertionError("Exogenous request streams differ")
                    m=target_receipt["metrics"]
                    rows.append(dict(seed=seed,demand=index,drop_each=level,
                        replicas=int(x.sum()),stages_covered=int(x.any(1).sum()),
                        reward_sum=m["reward_sum"],penalized_e2e_seconds=m["task_penalized"],
                        p99_seconds=m["p99"],censored=m["censored"],terminal_backlog=m["terminal"],
                        severe=m["severe"],total_cost=m["total"],
                        baseline_reward_diff=m["reward_sum"]-receipt["metrics"]["reward_sum"],
                        receipt=str(out/task["name"]/"receipt.json")))
            except Exception as exc:
                entry=dict(seed=seed,demand=index,type=type(exc).__name__,message=str(exc))
                failures.append(entry);save(out/f"failure_{seed}_{index}.json",entry)
                if args.fail_fast:raise
    save(out/"summary.json",dict(registration=registration,runs=rows,failures=failures))
    print(json.dumps(dict(successful_runs=len(rows),failures=len(failures),out=str(out))))

def self_test():
    import numpy as np
    base=np.ones((28,32),dtype=bool)
    score=np.tile(np.arange(32,dtype=float),(28,1))
    reduced=reduce_by_actor_score(base,score,3)
    assert np.all(reduced.sum(1)==29)
    assert not reduced[:,:3].any() and reduced[:,3:].all()
    last=reduce_by_actor_score(reduced,score,100)
    assert last.sum()==28 and not (last&~reduced).any()
    print("self-test passed")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--history",type=Path);p.add_argument("--output",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[20261113,20261117])
    p.add_argument("--indices",type=int,nargs="+",default=[200,203])
    p.add_argument("--windows",type=int,choices=[16,168],default=16)
    p.add_argument("--levels",type=int,nargs="+",default=[0,2,4,6,8])
    p.add_argument("--fail-fast",action="store_true");p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:return self_test()
    if not a.history or not a.output:p.error("Both --history and --output are required")
    if min(a.levels)<0 or len(set(a.levels))!=len(a.levels) or 0 not in a.levels:
        p.error("Levels must be unique, nonnegative, and include zero")
    run_pilot(a)

if __name__=="__main__":main()
