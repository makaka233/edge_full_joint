"""Recover complete native-physical receipts after a P34 string-action parser error.

Reads actual recorded 168 rows and native summary. NEVER recomputes or invents
missing rows, never changes physics, and retains the original error record.
"""
from __future__ import annotations
import argparse,json,csv,hashlib
from pathlib import Path

def recover(root,arm,seed,case):
    rows=list(csv.DictReader((root/'windows.csv').open()))
    assert len(rows)==168
    assert rows[0]['action']=='BOOTSTRAP'
    assert all(row['action']=='KEEP' for row in rows[1:])
    assert [int(row['period']) for row in rows]==list(range(1,169))
    assert all(row['active_matrix']==rows[0]['active_matrix'] for row in rows)
    stat=json.loads((root/'summary.json').read_text())
    assert stat['periods']==168 and stat['redeploy']==0 and stat['changes']==0
    assert stat['seed']==seed
    stat.update(arm=arm,model_seed=seed,holdout_case=case,all_windows=168,
         forced_keep_after_opening=True,s_frozen=True,d_frozen=True,t_not_trained=True,
         original_reward_unchanged=True,original_physics_unchanged=True,
         recovered_from_native_complete_rows_after_parser_failure=True,
         windows_sha256=hashlib.sha256((root/'windows.csv').read_bytes()).hexdigest())
    (root/'P34_receipt.json').write_text(json.dumps(stat,indent=2)+'\n')
    print('RECOVERED_168',seed,arm,stat['reward'],stat['task_penalized'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--case',type=int,required=True);p.add_argument('--arm',required=True)
    a=p.parse_args();recover(a.root,a.arm,a.seed,a.case)
