#!/usr/bin/env python3
"""Fail-closed engineering release gate for the isolated simulation-core build.

A PASS marks *engineering acceptance only*, not RL convergence or optimization.
This script cannot substitute for the missing original-P9 physical trace export:
it requires real independent Python-vs-C++ comparator receipts.
"""
from __future__ import annotations
import argparse,hashlib,json,re,sys
from pathlib import Path
from .acceptance_source_integrity import verify as verify_actual_p9_tapes

from ..paths import PROJECT, PACKAGE, CONFIG, NATIVE, RESULTS, TESTS, FIXTURES
ROOT=PROJECT
DEFAULT_OUTPUT=RESULTS/'NATIVE_7200S_ACCEPTANCE'
SOURCE_BLOBS={
    'agents.py':'15c8196179a91d0de55fd63ed094f45af9bd6bac',
    'replay.py':'10a7378226ba84db981db82698968cd3aad0d660',
    'edge_s_agent.py':'9d67ec6032fd23613a0c58231e778ca91e604b4b',
    'p8_learning.py':'64f7209d45dc162057b592b30498c513ffa0e765',
    'user_lifecycle.py':'5dd7fa5dfe1337335148990fac16e791384683b8',
    'long_demand.py':'df1a1b7784e0ed110766b8dfbf847532a807596f',
    '_engine/dynamic.py':'4557c863bc167afdcd7ce442780ce324c6728ff1',
}
REQUIRED_PHYSICAL_CASES=('normal_low','normal_high','legal_bad_overload',
                         'keep_redeploy','deadline_boundary','learned_S',
                         'full_state_resume')

def verify_blob(rel,expected):
    p=FIXTURES/'source_reference'/rel
    b=p.read_bytes()
    computed=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    return computed==expected

def check(unit_log,short_dir,long_dir,p9_dir):
    checks={};errors=[]
    checks['original_source_git_blobs']=all(verify_blob(p,s) for p,s in SOURCE_BLOBS.items())
    if not checks['original_source_git_blobs']:errors.append('Original Git source SHA check failed')
    log=Path(unit_log)
    summary=re.search(r'(\d+) passed',log.read_text() if log.exists() else '')
    checks['independent_semantic_test_suite']=bool(summary and int(summary.group(1))>=49 and 'failed' not in log.read_text().lower())
    checks['semantic_tests_executed']=int(summary.group(1)) if summary else 0
    if not checks['independent_semantic_test_suite']:errors.append('Source parity and physics unit suite needs 49+ green tests')
    # Original Python-vs-C++ full-event evidence must exist for each hard case.
    counts={}
    for case in REQUIRED_PHYSICAL_CASES:
        path=Path(p9_dir)/f'{case}.json'
        try:
            checked=verify_actual_p9_tapes(case,path,minimum_records=1000)
            good=checked['status']=='PASS'
            checks[f'original_P9_physics_{case}']=good
            counts[case]=checked['comparison_records'] if good else 0
        except (OSError,ValueError,TypeError,AssertionError,KeyError,json.JSONDecodeError):
            checks[f'original_P9_physics_{case}']=False
            counts[case]=0
        if not checks[f'original_P9_physics_{case}']:errors.append(f'Original P9 physical trace comparison missing/invalid: {case}')
    checks['p9_reference_record_counts']=counts
    # Formal full-load acceptance, never permit diagnostic rate or a short prefix.
    try:
        from . import verify_official, validate_official_metrics
        prefix=verify_official.verify(short_dir,long_dir)
        reports={}
        for period,folder in ((168,short_dir),(336,long_dir)):
            reports[str(period)]=[validate_official_metrics.validate(folder,seed,period,complete=True)
                                   for seed in (13,14)]
        checks['formal_20rps_two_seeds_168_336']='PASS'
        checks['formal_20rps_summaries']=reports
        checks['causal_prefix_evidence']=prefix
    except (Exception,AssertionError) as exc:
        checks['formal_20rps_two_seeds_168_336']='BLOCKED'
        checks['formal_evidence_error']=repr(exc)
        errors.append('Formal 20req/s paired 168GS and 336GS (two seeds) unavailable or invalid')
    status='PASS' if not errors else 'BLOCKED'
    return dict(status=status,scope='Simulation core engineering verification (NOT algorithm convergence)',
                verified_branch_allowed=(status=='PASS'),checks=checks,blockers=errors,
                immutable_physics_reward_training_algorithms=True,
                warning='Do not publish simulation-core-rebuild-verified unless this gate is PASS')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--unit-log',type=Path,default=DEFAULT_OUTPUT/'acceptance/strict_unit_tests_official.log')
    ap.add_argument('--short-dir',type=Path,default=DEFAULT_OUTPUT/'formal168_seed13_14')
    ap.add_argument('--long-dir',type=Path,default=DEFAULT_OUTPUT/'formal336_seed13_14')
    ap.add_argument('--p9-dir',type=Path,default=DEFAULT_OUTPUT/'acceptance/p9_direct_comparisons')
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT/'acceptance/release_gate.json')
    ap.add_argument('--strict',action='store_true')
    a=ap.parse_args()
    receipt=check(a.unit_log,a.short_dir,a.long_dir,a.p9_dir)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(status=receipt['status'],blockers=receipt['blockers']),indent=2,ensure_ascii=False))
    if a.strict and receipt['status']!='PASS':return 2
    return 0
if __name__=='__main__':raise SystemExit(main())
