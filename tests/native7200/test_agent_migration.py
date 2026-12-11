"""Zero-GS contracts for moving existing agents into their owning packages."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[2]
REFERENCE = json.loads((PROJECT / 'tests/fixtures/native7200/agent_ast_reference.json')
                       .read_text(encoding='utf-8'))


class NormalizeImport(ast.NodeTransformer):
    """The sole allowed method-body change is the replay dtype import path."""
    def visit_ImportFrom(self, node):
        if node.module == 'native_bridge':
            assert [(alias.name, alias.asname) for alias in node.names] == [('SAMPLE_DTYPE', None)]
            node.module = 'edge_joint.native7200.native_bridge'
        return node


def normalized_hash(node):
    canonical = NormalizeImport().visit(copy.deepcopy(node))
    return hashlib.sha256(ast.dump(canonical, include_attributes=False).encode()).hexdigest()


@pytest.mark.parametrize('reference', REFERENCE['definitions'], ids=lambda x: x['name'])
def test_migrated_agent_computation_ast_matches_frozen_source(reference):
    tree = ast.parse((PROJECT / reference['target']).read_text(encoding='utf-8'))
    matches = [node for node in tree.body
               if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == reference['name']]
    assert len(matches) == 1
    assert normalized_hash(matches[0]) == reference['normalized_ast_sha256']


def test_migrated_agent_definitions_are_owned_once_and_do_not_import_legacy_entry():
    expected = {}
    for reference in REFERENCE['definitions']:
        expected.setdefault(reference['target'], set()).add(reference['name'])
    for target, names in expected.items():
        tree = ast.parse((PROJECT / target).read_text(encoding='utf-8'))
        assert {node.name for node in tree.body
                if isinstance(node, (ast.ClassDef, ast.FunctionDef))} == names
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not node.module.startswith(('research.', 'scripts.', 'formal_', 'strict_agents'))
                assert node.module != 'native_bridge'
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert ast.unparse(node.func) != 'sys.path.insert'


def test_agent_construction_uses_canonical_classes_without_loading_native_engine():
    # A fresh interpreter guards against earlier tests having populated aliases.
    code = '''
import sys
from edge_d.native7200 import DirectMatrix39
from edge_s.native7200 import StrictS, DuelingS24
from edge_joint.native7200.timing import StrictP8, Timing74, DSample
s = StrictS(13)
d = StrictP8(13)
assert type(s.online) is DuelingS24
assert type(d.d) is DirectMatrix39
assert type(d.t) is Timing74
assert type(s).__module__ == 'edge_s.native7200'
assert type(d).__module__ == 'edge_joint.native7200.timing'
assert DSample.__module__ == 'edge_joint.native7200.timing'
assert not any(name.startswith(('research.', 'scripts.')) for name in sys.modules)
assert 'edge_joint.native7200.native_bridge' not in sys.modules
assert 'native_bridge' not in sys.modules
assert 'formal_agents' not in sys.modules
assert 'strict_agents' not in sys.modules
'''
    completed = subprocess.run([sys.executable, '-B', '-c', code], cwd=PROJECT,
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
