"""EXP125R2 evidence-derived Stage A gate. Never authorizes physical work."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from scripts.exp125_guard import sha, write, stamp
from scripts.exp125r2_value_replay import ROOT as VALUE_ROOT

ROOT=Path('runs/results/EXP125R2')


def xml_result(path):
    suites=ET.parse(path).findall('.//testsuite')
    count=sum(int(s.get('tests',0)) for s in suites)
    bad=sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped'))
    return dict(passed=count>0 and bad==0,tests=count,not_passed=bad,path=str(path),sha256=sha(path))


def build():
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    value=read(VALUE_ROOT/'value_gate.json')
    preservation=read(ROOT/'zero_gs/preservation.json')
    protection=read(ROOT/'protection_after.json')
    suites={name:xml_result(ROOT/'zero_gs'/name) for name in
            ('regression_pytest.xml','integration_pytest_final.xml','preservation_pytest.xml','target_audit_pytest.xml')}
    tests_ok=all(s['passed'] for s in suites.values())
    protocol=read(VALUE_ROOT/'protocol.json')
    source_matches=all(sha(p)==digest for p,digest in protocol['code_sha256'].items())
    source_matches=source_matches and sha(protocol['document'])==protocol['document_sha256']
    checks={}
    def check(name,passed,path,reason):
        checks[name]=dict(passed=bool(passed),reason=reason,
            evidence=dict(path=str(path),sha256=sha(path)))
    check('fixed_four_arm_predictive_acceptance',value['passed'],VALUE_ROOT/'value_gate.json',
          'Fixed V/Q, causal-mean, tail and pressure inequalities; no post-result threshold changes.')
    check('causal_history_horizon_popart_and_cross_block_returns',tests_ok,ROOT/'zero_gs/regression_pytest.xml',
          'Causal context, terminal zero, no duplicate liability, raw PopArt preservation, and retained actual return revisions.')
    check('current_D_actor_credit_and_full_restore',suites['integration_pytest_final.xml']['passed'],
          ROOT/'zero_gs/integration_pytest_final.xml',
          'Fresh versions/log probabilities, real saved queue and pending experience/RNG restore; component fixture, not new physical rollout.')
    check('R1_D_S_preservation_and_fixed_CPU_panel',preservation['passed'] and suites['preservation_pytest.xml']['passed'],
          ROOT/'zero_gs/preservation.json',
          'Unchanged D/S/physics sources and original fixed CPU-panel regression. No claim about new physical reliability.')
    check('sealed_execution_and_protocol_match',source_matches,VALUE_ROOT/'protocol.json',
          'Executed algorithm and preregistered comparison retain their sealed source identity.')
    check('historical_SHA_protection',protection['passed'],ROOT/'protection_after.json',
          'All protected historical bytes checked after the work.')
    checks['nominal_experience_weight_balance']=value['checks']['C_D_nominal_period_weight_balanced']
    passed=all(x['passed'] for x in checks.values())
    result=dict(experiment='EXP125R2',at=stamp(),passed=passed,checks=checks,test_suites=suites,
        # Final suites are non-overlapping; failed attempts remain separately archived.
        final_tests=sum(s['tests'] for s in suites.values()),new_physical_GS=0,
        stage_B_authorized=False,stage_C_authorized=False,physical_jobs_authorized=[],
        failure_reasons=[k for k,v in checks.items() if not v['passed']],
        limitations=['Historical datasets already used in earlier rounds; not fresh independent generalization.',
                    'Historical chosen-action return prediction is not a counterfactual calibration of T.',
                    'Balanced nominal weights do not imply equal gradients after PopArt, clipping or Adam.',
                    'No physical execution seal or budget is created by this report.'])
    write(ROOT/'stage_a_gate.json',result)
    write('research/EXP125R2/evidence/stage_a_gate.json',result)
    print(json.dumps(dict(passed=passed,failures=result['failure_reasons'],tests=result['final_tests'],new_physical_GS=0)))


if __name__=='__main__':build()
