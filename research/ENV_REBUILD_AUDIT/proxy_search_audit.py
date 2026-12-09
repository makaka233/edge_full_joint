"""Zero-physical-GS reconstruction of the static search budget and final layouts."""
import argparse,json
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
from edge_joint import matched_service as native
from scripts import exp115_train,exp115_parallel
from scripts.prepare_joint_inputs import prepare
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.ENV_REBUILD_AUDIT.physical import edit,matrix,save

def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    prepare();torch.set_num_threads(1);native.install('multi');native.ROOT=a.runtime/'private_proxy_audit';exp115_parallel.plan_guard=lambda _:nullcontext()
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate'];reports=[]
    for seed in (20261113,20261117):
        for index in (200,203):
            env=native.world(exp115_train.make_case(20261220,'test',index),candidate)
            base=matrix(json.loads((a.runtime/f'{seed}_{index}_static_identity/layout.json').read_bytes())['matrix'])
            for mode in ('optimized','reduce_8','reduce_12','expand_3'):
                initial=base.copy()
                if '_' in mode:
                    op,count=mode.split('_')
                    for _ in range(int(count)):initial=edit(env,initial,'remove' if op=='reduce' else 'add')
                result,audit=optimize_matrix(env,initial)
                expected=matrix(json.loads((a.runtime/f'{seed}_{index}_static_{mode}/layout.json').read_bytes())['matrix'])
                assert np.array_equal(result,expected)
                reports.append(dict(seed=seed,index=index,mode=mode,initial_replicas=int(base.sum()),final_replicas=int(result.sum()),
                     exact_reconstructed=True,physical_windows=0,**audit))
    save(Path(__file__).parent/'R1_PLACEMENT_VALUE/proxy_search_audit.json',reports)
    print(dict(cases=len(reports),legal_swaps_evaluated=sum(r['legal_swaps_evaluated'] for r in reports),executed_swaps=sum(len(r['moves']) for r in reports),physical_windows=0))
if __name__=='__main__':main()
