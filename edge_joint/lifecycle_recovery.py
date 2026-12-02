"""Reject replay of uncommitted work after a hard crash; never reset attempt counters."""
from pathlib import Path
import json
from copy import deepcopy

COUNTERS=('attempted','completed','events','tail_attempted','tail_completed',
          'D','baseline','S','T','engineering_D','engineering_baseline','engineering_S','engineering_T')

def ledger(root):
    p=Path(root)/'physical_budget.json'
    return json.loads(p.read_text(encoding='utf8'))

def stamp(state,root):
    current=ledger(root);state['execution_ledger_at_checkpoint']={k:current[k] for k in COUNTERS}

def assert_no_uncommitted_work(state,root):
    expected=state.get('execution_ledger_at_checkpoint')
    assert expected is not None,'No execution-ledger stamp; not a formal EXP112 resume checkpoint'
    actual={k:ledger(root)[k] for k in COUNTERS}
    assert expected==actual,'Uncommitted physical/gradient work exists after snapshot; refuse automatic replay or budget reset'

def formula_check(root):
    s={};stamp(s,root);assert_no_uncommitted_work(s,root)
    for k in ('attempted','completed','T','S','D'):
        bad=deepcopy(s);bad['execution_ledger_at_checkpoint'][k]+=1
        try:assert_no_uncommitted_work(bad,root)
        except AssertionError:pass
        else:raise AssertionError('Uncommitted work was accepted: '+k)
    return dict(checkpoint_budget_matches=True,uncommitted_physics_and_gradients_rejected=True)
