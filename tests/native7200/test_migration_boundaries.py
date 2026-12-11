"""Package and inspection boundaries; no simulator or training windows."""
import ast
import io
import pickle
import sys

import pytest

from edge_joint.native7200.configuration import SOURCE_FILES
from edge_joint.native7200.paths import PROJECT
from edge_joint.native7200.validation.compare_migration import InspectionUnpickler


def test_runtime_imports_have_no_research_or_script_dependency():
    for relative in SOURCE_FILES:
        if not relative.endswith('.py'):
            continue
        for node in ast.walk(ast.parse((PROJECT / relative).read_text(encoding='utf-8'))):
            names = ([node.module or ''] if isinstance(node, ast.ImportFrom) else
                     [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            assert not any(name.split('.')[0] in ('research', 'scripts', 'tests') for name in names), relative
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func) != 'sys.path.insert', relative


def test_inspection_map_uses_canonical_class_without_global_aliases():
    from edge_s.native7200 import StrictS
    before = set(sys.modules)
    restored_class = InspectionUnpickler(io.BytesIO(b'cstrict_agents\nStrictS\n.')).load()
    assert restored_class is StrictS
    assert not ({'strict_agents', 'formal_agents', 'formal_demand'} & (set(sys.modules) - before))


def test_unknown_legacy_class_is_not_guessed():
    with pytest.raises(pickle.UnpicklingError, match='Unregistered legacy class'):
        InspectionUnpickler(io.BytesIO(b'cstrict_agents\nUnknownClass\n.')).load()


def test_training_restore_cannot_use_inspection_unpickler():
    text = (PROJECT / 'edge_joint/native7200/training_checkpoint.py').read_text(encoding='utf-8')
    tree = ast.parse(text)
    load = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'load_cp')
    calls = [n for n in ast.walk(load) if isinstance(n, ast.Call)]
    assert not any('Inspection' in ast.unparse(n.func) or 'load_trusted_old' in ast.unparse(n.func) for n in calls)
    torch_load = next(n for n in calls if ast.unparse(n.func) == 'torch.load')
    assert not any(k.arg == 'pickle_module' for k in torch_load.keywords)
    assert "manifest['code_sha256'] != code_identity()" in ast.unparse(load)
