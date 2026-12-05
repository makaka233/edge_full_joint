"""Build the Stage A gate from sealed evidence. No override and no simulator."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from scripts.exp125_guard import sha, write, stamp

ROOT=Path('runs/results/EXP125R1')

def build():
    def read(name):return json.loads((ROOT/name).read_text('utf8'))
    capacity=read('capacity/verification.json')
    reproduction=read('capacity/reproduction_verdict.json')
    value=read('value_replay/value_gate.json')
    protection=read('protection_after.json')
    suite=ET.parse(ROOT/'zero_gs/pytest.xml').findall('.//testsuite')
    test_count=sum(int(t.get('tests',0)) for t in suite)
    bad=sum(int(t.get(k,0)) for t in suite for k in ('errors','failures','skipped'))
    tests_ok=bool(test_count) and bad==0
    checks={}
    def check(name,passed,reason,path):
        file=ROOT/path
        checks[name]=dict(passed=bool(passed),reason=reason,evidence=dict(path=str(file),sha256=sha(file)))
    check('legal_cpu_coordination',capacity['passed_capacity_panel'],
          'All enumerated 24 original + 24 fixed historical confirmation draws; original legality, both known negatives, no sampled avoidable overload.', 'capacity/verification.json')
    check('CPU_source_bound_reproduction',reproduction['passed'],
          'Separately sealed repetition of the original 48 identities, no new independent sample and no new physical GS.', 'capacity/reproduction_verdict.json')
    check('score_control_and_stochastic_policy',tests_ok,
          'New decoder control, original legal action set, same Gaussian and restorable RNG; finite evidence, not future stability.', 'zero_gs/pytest.xml')
    check('cross_block_target_mathematics',tests_ok,
          'Observed rewards revise prior rows across 8-GS boundaries; only true world terminal clears bootstrap.', 'zero_gs/pytest.xml')
    check('long_value_prediction',value['passed'],
          'Fixed pre-result inequalities against old_once, equal-presentation old_replay, causal mean horizon baseline and frozen external historical states.', 'value_replay/value_gate.json')
    check('timing_value_structure',tests_ok,
          'KEEP candidate independence, exact identical-layout equality and different-layout sensitivity; physical action calibration remains unverified.', 'zero_gs/pytest.xml')
    check('S_credit_regression',tests_ok,
          'Unchanged scheduler source; residence/deadline identities and known-settlement alias regression.', 'zero_gs/pytest.xml')
    check('full_restore_and_live_entry',tests_ok,
          'Actual new decoder/critic entry, current behavior validation, real saved queue and unfinished cross-block ledger restore.', 'zero_gs/pytest.xml')
    check('historical_protection',protection['passed'],'Pre/post byte SHA256 of all protected history.', 'protection_after.json')
    passed=all(c['passed'] for c in checks.values())
    sources=['edge_joint/core_deployment.py','edge_joint/joint_action_design.py','edge_joint/core_value.py',
             'edge_joint/long_credit.py','edge_joint/system_scheduler.py','scripts/exp125_train.py']
    result=dict(experiment='EXP125R1',at=stamp(),passed=passed,checks=checks,zero_GS_tests=test_count,
        new_physical_GS=0,physical_jobs_authorized=[],stage_B='requires separate sealed protocol even if A passes',
        stage_C_authorized=False,source_sha256={p:sha(p) for p in sources},
        failure_reasons=[name for name,c in checks.items() if not c['passed']])
    # This report does not manufacture an execution seal or register physical jobs.
    write(ROOT/'stage_a_gate.json',result)
    write(Path('research/EXP125R1/evidence/stage_a_gate.json'),result)
    print(json.dumps(dict(passed=passed,tests=test_count,failures=result['failure_reasons'],physical_GS=0)))

if __name__=='__main__':build()
