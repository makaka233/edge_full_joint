"""Historical regressions are read-only; evidence is redirected to this round."""
import ast
from pathlib import Path
import subprocess
import importlib.util

BASE='8d880169df0c8713e8530b2f65d9e1da52e7205a'

def test_existing_learning_definitions_and_scheduler_are_preserved():
    for name in ('edge_joint/core_deployment.py','edge_joint/joint_action_design.py','edge_joint/core_value.py'):
        old=ast.parse(subprocess.check_output(['git','show',f'{BASE}:{name}']).decode('utf8'))
        new=ast.parse(Path(name).read_text('utf8'))
        current={n.name:ast.dump(n,include_attributes=False) for n in new.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for node in old.body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                assert current[node.name]==ast.dump(node,include_attributes=False),(name,node.name)
    name='edge_joint/system_scheduler.py'
    # Git normalizes line endings; compare decoded logical text, and protect
    # original working bytes separately in the pre/post SHA manifest.
    assert subprocess.check_output(['git','show',f'{BASE}:{name}']).decode('utf8').replace('\r\n','\n')==Path(name).read_text('utf8')

def test_known_settlement_state_regression_writes_only_new_round(monkeypatch):
    spec=importlib.util.spec_from_file_location('exp125_scheduler_regression','tests/test_exp125_scheduler.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def routed(value):
        if value=='runs/results/EXP125/zero_gs/S_state_alias.json':
            value='runs/results/EXP125R1/zero_gs/S_state_alias.json'
        return Path(value)
    monkeypatch.setattr(module,'Path',routed)
    module.test_historical_known_credit_alias_is_fixed_without_future_information()
