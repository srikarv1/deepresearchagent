import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture
def prep(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('prep', scripts / 'prepare_preferences.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('budget,passes', [(200000, 3), (31791, 2)])
def test_pair_is_same_state_and_budget(prep, budget, passes):
    prompt = f'Round 2 | depth 2\nResearch budget {budget} | spent 17 | remaining {budget - 17}'
    row = {'round_id': 2, 'messages': [{'role': 'system', 'content': 'policy'},
                                       {'role': 'user', 'content': prompt}], 'candidates': []}
    for text, rating in [('keep A', 6), ('keep B', 7)]:
        row['candidates'].append({'completion': text, 'writer_allowance': 50000,
                                  'writer_input_tokens': 45000,
                                  'judge_ratings': [dict.fromkeys(prep.GYM_CRITERIA, rating)] * passes})
    bc, dpo = prep.training_rows(row)
    assert bc['messages'] == dpo['prompt'] + dpo['chosen']
    assert dpo['chosen'][0]['content'] == 'keep B'
    row['candidates'][0]['writer_allowance'] = 51000
    with pytest.raises(ValueError, match='allowance'):
        prep.training_rows(row)


def test_measured_quality_and_token_dominance(prep):
    record = {'round_id': 1, 'messages': [{'role': 'system', 'content': 'policy'}, {'role': 'user',
              'content': 'Round 1 | depth 1\nResearch budget 27 | spent 10 | remaining 17'}],
              'candidates': []}
    for name, rating, usage in [('expensive', 9, 15), ('efficient', 8, 8), ('historical', 7, 10)]:
        record['candidates'].append({'completion': name, 'writer_allowance': 88, 'writer_input_tokens': 33,
                                    'judge_ratings': [dict.fromkeys(prep.GYM_CRITERIA, rating)],
                                    'paid_research_input_tokens': usage, 'paid_research_output_tokens': 2})
    bc, dpo = prep.training_rows(record, quality_and_tokens=True)
    assert bc['messages'][-1]['content'] == 'efficient'
    assert dpo['rejected'][0]['content'] == 'historical'
    record['candidates'][1]['paid_research_input_tokens'] = 10
    assert prep.training_rows(record, quality_and_tokens=True) is None
    del record['candidates'][1]['paid_research_input_tokens']
    with pytest.raises(ValueError, match='measured'):
        prep.training_rows(record, quality_and_tokens=True)


def test_minimum_cover_preserves_corroboration(monkeypatch):
    pytest.importorskip('scipy.optimize')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from efficient_teacher import minimum_cover
    pages = {'a': {1, 2}, 'b': {1, 2}, 'c': {1}, 'd': {2}}
    assert minimum_cover(pages, {'a': 4, 'b': 4, 'c': 3, 'd': 3}, {'a', 'c', 'd'}, 2) == {'a', 'b'}
    assert minimum_cover({'a': set(), 'b': set()}, {'a': 4, 'b': 2}, {'a'}, 1) == {'a'}


def _teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import efficient_teacher
    return efficient_teacher


def test_coverage_target_keeps_corroboration_that_minimum_cover_drops(monkeypatch):
    teacher = _teacher(monkeypatch)
    pages = {'a': {1}, 'b': {1}, 'c': {1}, 'useless': set()}
    costs = {'a': 10, 'b': 10, 'c': 10, 'useless': 1}
    assert teacher.budgeted_coverage(pages, costs, {'a'}, 100) == {'a', 'b', 'c'}
    assert teacher.budgeted_coverage(pages, costs, {'a'}, 20) != {'a', 'b', 'c'}


def test_coverage_target_prefers_uncovered_points_and_respects_the_budget(monkeypatch):
    teacher = _teacher(monkeypatch)
    pages = {'a': {1}, 'b': {1}, 'c': {2}}
    costs = {'a': 10, 'b': 10, 'c': 10}
    keep = teacher.budgeted_coverage(pages, costs, set(), 20)
    assert 'c' in keep and len(keep) == 2
    # A cheap page must not block a single page worth more.
    assert teacher.budgeted_coverage({'x': {1}, 'y': {1, 2, 3}}, {'x': 1, 'y': 10}, set(), 10) == {'y'}


def test_coverage_target_falls_back_and_reads_the_budget_from_the_prompt(monkeypatch):
    import pytest
    teacher = _teacher(monkeypatch)
    assert teacher.budgeted_coverage({'a': set()}, {'a': 1}, {'a'}, 10) == {'a'}
    assert teacher.context_budget('Round 1 | depth 1 | tokens used 5 | context budget 50000 | open branches 2') == 50000
    with pytest.raises(ValueError):
        teacher.context_budget('Round 1 | depth 1 | tokens used 5 | context budget none | open branches 2')
