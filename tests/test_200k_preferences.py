import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture
def prep(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('prep', scripts / 'prepare_200k_preferences.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pair_is_same_state_and_budget(prep):
    prompt = 'Round 2 | depth 2\nResearch budget 200000 | spent 120000 | remaining 80000'
    row = {'round_id': 2, 'messages': [{'role': 'system', 'content': 'policy'},
                                       {'role': 'user', 'content': prompt}], 'candidates': []}
    for text, rating in [('keep A', 6), ('keep B', 7)]:
        row['candidates'].append({'completion': text, 'writer_allowance': 50000,
                                  'writer_input_tokens': 45000,
                                  'judge_ratings': [dict.fromkeys(prep.GYM_CRITERIA, rating)] * 3})
    bc, dpo = prep.training_rows(row)
    assert bc['messages'] == dpo['prompt'] + dpo['chosen']
    assert dpo['chosen'][0]['content'] == 'keep B'
    row['candidates'][0]['writer_allowance'] = 51000
    with pytest.raises(ValueError, match='allowance'):
        prep.training_rows(row)
