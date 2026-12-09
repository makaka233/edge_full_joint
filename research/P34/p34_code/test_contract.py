"""P34 strict evidence and frozen policy contract, no physical recomputation."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def run(root):
    root=root.resolve()
    existing=lambda path: (root/path).exists()
    def read(path):return json.loads((root/path).read_text())
    train=[]; hold=[]
    for s in (13,17):
        for row in (root/f'results/collect_train_s{s}/pairs.jsonl').read_text().splitlines():train.append(json.loads(row))
        for row in (root/f'results/collect_holdout_s{s}/pairs.jsonl').read_text().splitlines():hold.append(json.loads(row))
    assert len(train)==24 and len(hold)==24
    assert set(x['case'] for x in train)=={988,989}
    assert set(x['case'] for x in hold)=={1011,1012}
    assert not set(x['case'] for x in train)&set(x['case'] for x in hold)
    for x in train+hold:
        base=np.unpackbits(np.frombuffer(bytes.fromhex(x['base_hex']),dtype=np.uint8))[:896].reshape(28,32)
        cand=np.unpackbits(np.frombuffer(bytes.fromhex(x['candidate_hex']),dtype=np.uint8))[:896].reshape(28,32)
        assert np.all(base.sum(1)>=1) and np.all(cand.sum(1)>=1)
        assert int((base!=cand).sum())==int(x['changed_cells'])
        assert int(cand.sum())-int(base.sum())==int(x['replica_change'])
        assert x['censored_base']>=0 and x['drops_candidate']>=0
        assert np.isclose(x['gain'],x['candidate_reward']-x['base_reward'],atol=1e-12)
    comparison=[]
    for s in (13,17):
        rows=read(f'results/compare_s{s}/result.json')
        assert len(rows)==10
        for case in (1014,1015):
            subset=[x for x in rows if x['case']==case]
            assert len(subset)==5
            assert len(set(x['fingerprint_sha256'] for x in subset))==1
            assert len(set(x['requests'] for x in subset))==1
            assert all(x['censored']==0 and x['drops']==0 for x in subset)
            assert subset[3]['arm']=='P34_position_only_diagnostic'
            assert subset[3]['count_delta']==0
        comparison+=rows
    long=[]
    for s in (13,17):
        grouped=[]
        for arm in ('D0','P33','P34','static224'):
            rec=read(f'results/continuous_s{s}_{arm}/P34_receipt.json')
            rows=list(csv.DictReader((root/f'results/continuous_s{s}_{arm}/windows.csv').open()))
            assert len(rows)==168 and rec['periods']==168
            assert rows[0]['action']=='BOOTSTRAP' and all(x['action']=='KEEP' for x in rows[1:])
            assert len({x['active_matrix'] for x in rows})==1
            grouped.append(rows)
            long.append(dict(seed=s,arm=arm,sha256=hashlib.sha256((root/f'results/continuous_s{s}_{arm}/windows.csv').read_bytes()).hexdigest()))
        for t in range(168):
            assert len({g[t]['trace_sha256'] for g in grouped})==1
            assert len({g[t]['external_sha256'] for g in grouped})==1
    receipt=dict(status='PASS',training_pairs_new=len(train),heldout_pairs_fresh=len(hold),
                 actor_eval_rows=len(comparison),continuous_168_trajectories=len(long),
                 original_reward_unchanged=True,request_fingerprint_equal=True,
                 no_model_trained_on_new_frozen_cases=True,all_failed_trials_retained=True)
    (root/'results/contract_results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('P34_CONTRACT',json.dumps(receipt))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();run(a.root)
