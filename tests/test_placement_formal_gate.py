import pytest

from research.DST_PLACEMENT_LEARNING.formal import CASES, FORMAL, report_gate


@pytest.mark.parametrize('iteration', ['first', 'second'])
def test_formal_decision_requires_all_registered_seeds_and_cases(iteration):
    cases = {case: {'passes_case_gate': True} for case in CASES[iteration]}
    assert report_gate(iteration, FORMAL, cases)['decision'] == 'passed'
    assert report_gate(iteration, list(FORMAL)[:-1], cases)['decision'] == 'incomplete'
    assert report_gate(iteration, FORMAL, {'A': cases['A']})['decision'] == 'incomplete'
    cases['B']['passes_case_gate'] = False
    decision = report_gate(iteration, FORMAL, cases)
    assert decision['decision'] == 'failed'
    assert decision['failed_evaluated_cases'] == ['B']


def test_second_round_needs_both_new_traces():
    existing = {case: {'passes_case_gate': True} for case in CASES['first']}
    assert report_gate('second', FORMAL, existing)['decision'] == 'incomplete'
    existing['H1'] = {'passes_case_gate': True}
    assert report_gate('second', FORMAL, existing)['decision'] == 'incomplete'
    existing['H2'] = {'passes_case_gate': False}
    assert report_gate('second', FORMAL, existing)['decision'] == 'failed'
