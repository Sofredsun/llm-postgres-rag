import pytest

from src.evaluation import load_questions, score_result
from src.retrieval import Corpus


def test_control_set_has_three_cases_of_each_type():
    cases = load_questions(Corpus())
    assert len({case['id'] for case in cases}) == 12
    for kind in ('direct', 'paraphrased', 'multi_source', 'unanswerable'):
        assert sum(case['type'] == kind for case in cases) == 3
    assert all(case['missing_data'] for case in cases if case['type'] == 'unanswerable')


def test_partial_text_is_scored_independently_of_citations():
    case = next(case for case in load_questions(Corpus()) if case['id'] == 'q11')
    context = [dict(passage, id=str(i)) for i, passage in enumerate(case['reference_passages'])]
    result = {
        'validation': 'ok', 'context': context,
        'answer': {'status': 'partial', 'source_ids': ['0', '1'], 'answer': case['facts'][0]},
    }
    score = score_result(result, case, judge=lambda question, answer, rubric: [True, False])
    assert score['json_valid'] is True
    assert score['evidence_cited'] == 2
    assert score['status_correct'] is False
    assert score['facts_correct'] == 1
    assert score['factual_completeness'] == 'partial'


def test_incomplete_passage_supports_partial_context_status():
    case = next(case for case in load_questions(Corpus()) if case['id'] == 'q11')
    context = [dict(case['reference_passages'][0], id='0')]
    result = {
        'validation': 'ok', 'context': context,
        'answer': {'status': 'partial', 'source_ids': ['0'], 'answer': case['facts'][0]},
    }
    score = score_result(result, case)
    assert score['status_matches_reference_context'] is True
    assert score['evidence_in_context'] == 1
    assert score['factual_completeness'] is None


def test_unanswerable_status_and_explanation_are_scored_separately():
    case = next(case for case in load_questions(Corpus()) if case['id'] == 'q12')
    result = {
        'validation': 'ok', 'context': [],
        'answer': {'status': 'insufficient_context', 'source_ids': [], 'answer': 'Неизвестно.'},
    }
    score = score_result(result, case, judge=lambda question, answer, rubric: [False])
    assert score['status_correct'] is True
    assert score['missing_data_explained'] is False
    assert score['facts_correct'] is None


@pytest.mark.parametrize(('validation', 'expected'), [
    ('invalid_schema', True), ('invalid_json', False), ('empty_context', None),
])
def test_json_validity_is_independent_of_answer_schema(validation, expected):
    case = next(case for case in load_questions(Corpus()) if case['id'] == 'q01')
    score = score_result({'answer': None, 'context': [], 'validation': validation}, case)
    assert score['json_valid'] is expected
