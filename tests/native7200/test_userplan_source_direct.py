"""Exact original UserPlan.generate/identity/summary against 182 and 350 GS port."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import ast,copy,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import pytest

ROOT=PROJECT
HERE=FIXTURES
from edge_joint.native7200.formal_userplan import UserPlan as MigratedUserPlan, make_plan, REGIONS, CONFIG

FILE=HERE/'source_reference'/'user_lifecycle.py'
SOURCE_SHA='5dd7fa5dfe1337335148990fac16e791384683b8'

# Load original class definition unchanged, not its imports of unrelated Env.
tree=ast.parse(FILE.read_text())
node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UserPlan')
namespace={'np':np,'hashlib':hashlib,'json':json,'deepcopy':copy.deepcopy,'Path':Path}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(FILE),'exec'),namespace)
OriginalUserPlan=namespace['UserPlan']


def test_original_userplan_source_sha():
    assert subprocess.check_output(['git','hash-object',str(FILE)],text=True).strip()==SOURCE_SHA


@pytest.mark.parametrize('seed,mode,n',[(13,'variable',168),(14,'variable',168),(13,'variable',336),(14,'variable',336),(13,'stable',168)])
def test_original_userplan_exact_182_350_prefix_and_identity(seed,mode,n):
    base=json.loads(CONFIG.read_text())
    base['plan_periods']=max(182,n+14)
    reference=OriginalUserPlan.generate(base,seed,mode,REGIONS)
    migrated=make_plan(seed,mode,training_steps=n)
    assert reference.identity==migrated.identity
    assert reference.records==migrated.records
    assert reference.uid==migrated.uid
    assert np.array_equal(reference.access,migrated.access)
    assert np.array_equal(reference.group,migrated.group)
    assert np.array_equal(reference.counts,migrated.counts)
    assert reference.joins==migrated.joins and reference.leaves==migrated.leaves
    for p in range(base['plan_periods']):
        assert np.array_equal(reference.active[p],migrated.active[p])
    for p in range(1,n+1):
        assert np.array_equal(reference.summary(p),migrated.summary(p))
