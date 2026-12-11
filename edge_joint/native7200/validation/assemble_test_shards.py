#!/usr/bin/env python3
"""Prove that a memory-limited sharded test run covered the complete suite.

This is an auditable receipt, not a replacement for strict original-P9
physical trace comparison or formal 20 req/s multi-week runtime evidence.
"""
from __future__ import annotations
import hashlib,json,re,subprocess,sys
from pathlib import Path
from ..paths import PROJECT, PACKAGE, CONFIG, NATIVE, RESULTS, TESTS, FIXTURES
ROOT=PROJECT
ACCEPTANCE=RESULTS/'NATIVE_7200S_ACCEPTANCE'/'acceptance'
SHARDS={
 '01_temporal.log':['tests/native7200/test_336_semantics.py'],
 '02_demand_source.log':['tests/native7200/test_demand_source_direct.py'],
 '03_semantics.log':['tests/native7200/test_formal_training_semantics.py'],
 '04_p7p8_source.log':['tests/native7200/test_p7_source_direct.py','tests/native7200/test_p8_source_direct.py'],
 '05_p9_direct.log':['tests/native7200/test_p9_archived_source_direct.py','tests/native7200/test_p9_cli_reference_and_preflight.py',
       'tests/native7200/test_p9_native_event_export.py','tests/native7200/test_p9_learned_s_event_trace.py',
       'tests/native7200/test_p9_trace_switch.py','tests/native7200/test_p9_tape_comparator.py'],
 '06_physical_gate.log':['tests/native7200/test_physical_state_metamorphic.py',
       'tests/native7200/test_release_gate_fail_closed.py','tests/native7200/test_release_receipt_reverification.py'],
 '07_userplan.log':['tests/native7200/test_userplan_source_direct.py'],
}
def collected(paths):
    proc=subprocess.run([sys.executable,'-m','pytest','--collect-only','-q',*paths],
        cwd=ROOT,capture_output=True,text=True)
    if proc.returncode:raise RuntimeError(proc.stdout+'\n'+proc.stderr)
    return {x.strip() for x in proc.stdout.splitlines() if x.startswith('tests/') and '::' in x}

def assemble():
    # Every added module belongs to an explicit extra shard; no unrun test is counted.
    assigned={path for paths in SHARDS.values() for path in paths}
    extra=sorted(p.relative_to(PROJECT).as_posix() for p in TESTS.glob('test_*.py') if p.relative_to(PROJECT).as_posix() not in assigned)
    shards=dict(SHARDS)
    if extra:shards['08_additional.log']=extra
    all_items=collected(['tests/native7200/']);observed=set();results=[];total=0
    for filename,modules in shards.items():
        log=ACCEPTANCE/'test_shards'/filename
        raw=log.read_bytes();txt=raw.decode()
        hits=re.findall(r'(\d+) passed',txt)
        if len(hits)!=1 or 'failed' in txt.lower() or 'error' in txt.lower():
            raise ValueError(f'Non-green test shard {filename}')
        n=int(hits[0]);identities=collected(modules)
        if n!=len(identities):raise ValueError(f'Count mismatch {filename}: {n} vs collected {len(identities)}')
        if observed.intersection(identities):raise ValueError(f'Test collection overlaps in {filename}')
        observed.update(identities);total+=n
        results.append(dict(file=str(log.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),
                            executed=n,modules=modules,identities_sha256=hashlib.sha256(
                            '\n'.join(sorted(identities)).encode()).hexdigest()))
    if observed!=all_items:raise ValueError(f'Shards miss {len(all_items-observed)} tests or include unexpected items')
    result=dict(status='PASS',scope='All CURRENT regression tests independently executed in disjoint shards',
                executed=total,tests_collected=len(all_items),shards=results,
                warning='Does NOT grant publication while source P9/168-336 formal release gate is BLOCKED')
    (ACCEPTANCE/'strict_suite_shards.json').write_text(json.dumps(result,indent=2)+'\n')
    (ACCEPTANCE/'strict_unit_tests_official.log').write_text(
        f'{total} passed across {len(results)} mutually exclusive pytest shards; evidence SHA in strict_suite_shards.json\n')
    return result
if __name__=='__main__':
    r=assemble();print(json.dumps({k:r[k] for k in ('status','executed','tests_collected')},indent=2))
