"""Immutable scene/model registration and explicit unique physical allocations."""
from pathlib import Path
from edge_joint import runtime as core
from comparison.evaluate import REPO,implementation as parent_implementation
from .environment import register_points

ROOT=REPO/'runs/results/comparison_evaluation/eight_scenarios'
REPORT=REPO/'research/EIGHT_SCENARIO_EVALUATION'


def sources():
    z=parent_implementation()
    for f in Path(__file__).parent.rglob('*'):
        if f.is_file() and f.suffix in ('.py','.json'):z[f.relative_to(REPO).as_posix()]=core.sha(f)
    return z


def register(root=ROOT):
    assert (root/'protected_before.json').exists(),'Seal protected source/models/history before preparation'
    if (root/'protocol.json').exists():return core.read(root/'protocol.json')
    base=core.read(REPO/'runs/results/comparison_evaluation/public/protocol.json')
    levels,points,environments=register_points()
    environments.sort(key=lambda p:(p['key']!='baseline',p['key']))
    assert len(points)==43 and len(environments)==35
    jobs=[dict(id=f"{e['key']}.{method}.{seed}",environment=e['key'],method=method,seed=seed,periods=168)
          for e in environments for seed in base['seeds'] for method in ('proposed','deterministic')]
    for seed,m in base['models'].items():assert core.sha(REPO/m['path'])==m['sha256']
    p=dict(name='Frozen EXP115 eight-scenario P1/P3 sensitivity evaluation',
        base_commit='f6ff0bd4fff97119f1a66a553ef2e2c899a8357b',registered=core.now().isoformat(),
        candidate=base['candidate'],models=base['models'],seeds=base['seeds'],cases=base['cases'],
        levels=levels,points=points,environments=environments,jobs=jobs,
        planned_physical_gs=sum(j['periods'] for j in jobs),hard_limit=sum(j['periods'] for j in jobs),
        baseline_physical_gs=672,extra_retry_budget=0,gradients=0,
        aliases='43 nominal points; 9 exactly equal baseline aliases; 35 unique effective configurations',
        replicas='No runtime quota; MILP covers one each only to certify existence',
        S3='round(initial/minimum/maximum/target_max_step * level/3500); reference_users and summary_scale stay3500; original test.0 stable population with identity turnover',
        S4='same RNG and user intervals; access changes; preference group may change through original access-conditional distribution',
        comparison='Frozen-model sensitivity, not independently retrained optimum; no P2/P4/P5 performance',
        termination='168 ordinary windows plus original 8s tail; finite poor performance is recorded, not automatically retried',
        restore='safe 8-GS boundaries; committed snapshot and attempts must agree; no replay of already attempted periods',
        concurrency='independent OS processes; torch_threads=1; maximum4 workers',
        frozen_sha256={f.name:core.sha(f) for f in core.FROZEN.glob('*.json')},
        deterministic_formula_sha256=core.sha(REPO/'comparison/deterministic_scheduling/method.py'))
    core.write(root/'protocol.json',p);return p


def finalized_jobs(root=ROOT):
    p=core.read(root/'protocol.json');zero=core.read(root/'preflight.json');assert zero['passed']
    legality={(r['key'],r['seed']):r['feasibility']['stages']['feasible'] for r in zero['reports']}
    jobs=[{**j,'feasible':legality[j['environment'],j['seed']]} for j in p['jobs']]
    return jobs


def seal_execution(root=ROOT):
    p=core.read(root/'protocol.json');zero=core.read(root/'preflight.json')
    assert zero['passed']
    manifest=dict(protocol_sha256=core.sha(root/'protocol.json'),preflight_sha256=core.sha(root/'preflight.json'),
                  sources=sources(),jobs=finalized_jobs(root),gradient_updates=0)
    manifest['executable_gs']=sum(j['periods'] for j in manifest['jobs'] if j['feasible'])
    path=root/'execution_manifest.json'
    if path.exists():assert core.read(path)==manifest,'Registered execution changed; audit before continuing'
    else:core.write(path,manifest)
    return manifest


def verify_execution(root=ROOT):
    m=core.read(root/'execution_manifest.json')
    assert m['sources']==sources(),'Source identity mismatch; do not silently resume changed physics/control'
    assert core.sha(root/'protocol.json')==m['protocol_sha256']
    assert core.sha(root/'preflight.json')==m['preflight_sha256']
    return m
