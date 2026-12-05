"""Read-only EXP125R1 regression; all produced evidence stays in EXP125R2.

CPU solves repeat the exact 48 already used state/action identities. They add
neither physical GS nor independent evidence about future deployment safety.
"""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import subprocess

import pytest

BASE = 'b227c38dc79672b5c4f767cd410549e0b335ff8d'
OUT = Path('runs/results/EXP125R2/zero_gs/preservation')
FROZEN = (
    'edge_joint/core_deployment.py',
    'edge_joint/joint_action_design.py',
    'edge_joint/system_scheduler.py',
    'edge_joint/long_credit.py',
    'edge_joint/joint_value.py',
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_bytes(path):
    return subprocess.run(['git', 'show', f'{BASE}:{path}'], check=True,
                          capture_output=True).stdout


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf8')


def test_D_S_and_credit_sources_preserved_from_verified_R1():
    recorded = json.loads(Path('research/EXP125R1/evidence/stage_a_gate.json').read_text('utf8'))['source_sha256']
    evidence = []
    for name in FROZEN:
        actual = Path(name).read_bytes()
        original = git_bytes(name)
        # Git may normalize checkout CRLF; both raw hashes and that explicit
        # normalization are recorded, never confused with raw byte identity.
        same_content = actual.replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n')
        historical_sha = recorded.get(name)
        item = dict(path=name, worktree_sha256=sha(actual), git_blob_sha256=sha(original),
                    same_raw_bytes=actual == original, same_checkout_normalized_content=same_content,
                    R1_recorded_worktree_sha256=historical_sha,
                    matches_R1_recorded_sha=None if historical_sha is None else sha(actual)==historical_sha)
        evidence.append(item)
    save('frozen_sources.json', dict(base=BASE, new_physical_GS=0, files=evidence))
    assert all(e['same_checkout_normalized_content'] for e in evidence)
    assert all(e['matches_R1_recorded_sha'] is not False for e in evidence)


def test_all_original_core_value_top_level_definitions_unchanged():
    name='edge_joint/core_value.py'
    before=ast.parse(git_bytes(name).decode('utf-8-sig'))
    after=ast.parse(Path(name).read_text('utf-8-sig'))
    kinds=(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)
    old={n.name:ast.dump(n,include_attributes=False) for n in before.body if isinstance(n,kinds)}
    new={n.name:ast.dump(n,include_attributes=False) for n in after.body if isinstance(n,kinds)}
    results={key:new.get(key)==value for key,value in old.items()}
    save('original_value_AST.json',dict(base=BASE,new_physical_GS=0,
        definitions_unchanged=results,new_definitions=sorted(set(new)-set(old))))
    assert results and all(results.values())


def test_exact_48_saved_CPU_candidates_reproduce_under_frozen_decoder(monkeypatch):
    from scripts import exp125r1_capacity as original
    prior=Path('runs/results/EXP125R1/capacity/panel.jsonl')
    if not prior.exists():pytest.skip('Protected original 48-state CPU evidence missing')
    destination=OUT/'CPU_reproduction'
    destination.mkdir(parents=True,exist_ok=True)
    # A repeated test invocation audits an existing successful sealed solve;
    # it never overwrites prior evidence or claims an additional solver run.
    # Any decoder/data change invalidates this reuse and requires a separately
    # named run rather than a silent replacement of the original result.
    if (destination/'reproduction_seal.json').exists():
        seal=json.loads((destination/'reproduction_seal.json').read_text('utf8'))
        verdict=json.loads((destination/'reproduction_verdict.json').read_text('utf8'))
        report=json.loads((OUT/'CPU_reproduction.json').read_text('utf8'))
        assert all(sha(Path(p).read_bytes())==h for p,h in seal['source_sha256'].items())
        assert sha(prior.read_bytes())==seal['original_panel_sha256']==report['prior_sha256']
        assert sha((destination/'reproduction.jsonl').read_bytes())==verdict['results_sha256']
        assert verdict['passed'] and report['exact_reproduction'] and report['overloads']==0
        assert verdict['repeated_identities']==report['repeated_identities']==48
        return
    copied=destination/'panel.jsonl'
    shutil.copyfile(prior,copied)
    before=sha(prior.read_bytes())
    monkeypatch.setattr(original,'ROOT',destination)
    original.reproduce_saved_panel()
    verdict=json.loads((destination/'reproduction_verdict.json').read_text('utf8'))
    panel=[json.loads(line) for line in prior.read_text('utf8').splitlines()]
    report=dict(experiment='EXP125R2',new_physical_GS=0,new_independent_samples=0,
        repeated_identities=len(panel),prior_panel=str(prior),prior_sha256=before,
        prior_unchanged=sha(prior.read_bytes())==before,exact_reproduction=verdict['passed'],
        overloads=sum(e['new']['minmax_certificate']['rho']>1+1e-6 for e in panel),
        max_rho=max(e['new']['minmax_certificate']['rho'] for e in panel),
        copy_range=[min(e['new']['copies'] for e in panel),max(e['new']['copies'] for e in panel)],
        seconds=verdict['seconds'],
        note='Reused R1 producer is redirected. Its nested experiment label remains R1 as producer provenance; this wrapper is the R2 regression. Fixed historical samples are not independent operational evidence.')
    save('CPU_reproduction.json',report)
    assert report['prior_unchanged'] and report['exact_reproduction']
    assert report['repeated_identities']==48 and report['overloads']==0
