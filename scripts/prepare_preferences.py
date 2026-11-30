"""Build BC and DPO inputs from judged training/development checkpoints.

One JSONL input row per checkpoint: query_id, messages (system and serialized
user state), round_id, and candidates. Each candidate has completion,
writer_allowance (tokens), writer_input_tokens, and judge_ratings (one dict of
the six DRG quality ratings per judge pass). Use reports produced under the
same frozen writer and evaluation settings. Existing reports from different
states are not candidate pairs. Run with INPUT.jsonl NEW_OUTPUT_DIRECTORY.
"""
import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

from clean_results import GYM_CRITERIA


def training_rows(record, *, quality_and_tokens=False):
    messages = record['messages']
    if [m['role'] for m in messages] != ['system', 'user']:
        raise ValueError('Expected system and user checkpoint messages')
    prompt = messages[1]['content']
    budget = re.search(r'^Research budget (\d+) \| spent (\d+) \| remaining (\d+)$', prompt, re.M)
    if not budget or int(budget[3]) == 0 or int(budget[2]) + int(budget[3]) != int(budget[1]):
        raise ValueError('Expected recorded checkpoint spend and positive remaining budget')
    round_match = re.search(r'^Round (\d+) \|', prompt, re.M)
    if not round_match or int(round_match[1]) != record['round_id']:
        raise ValueError('Checkpoint round mismatch')
    candidates = record['candidates']
    if len(candidates) < 2 or len({c['writer_allowance'] for c in candidates}) != 1:
        raise ValueError('Need competing actions under the same writer allowance')
    passes = len(candidates[0]['judge_ratings'])
    ranked = []
    for c in candidates:
        if not 0 < c['writer_input_tokens'] <= c['writer_allowance']:
            raise ValueError('Writer input outside allowance')
        ratings = c['judge_ratings']
        if not ratings or len(ratings) != passes or any(set(r) != set(GYM_CRITERIA) or
                                    any(not 0 <= x <= 10 for x in r.values()) for r in ratings):
            raise ValueError('Require matching pass counts and complete DRG rubric scores')
        score = statistics.mean(statistics.mean(r.values()) for r in ratings)
        support = statistics.mean(r['Support'] for r in ratings)
        paid = None
        if quality_and_tokens:
            usage = [c.get(k) for k in ('paid_research_input_tokens', 'paid_research_output_tokens')]
            if any(type(n) is not int or n < 0 for n in usage):
                raise ValueError('Require measured paid research input and output tokens per rollout')
            paid = sum(usage)
        ranked.append((score, support, c['completion'], paid))
    if len({r[2] for r in ranked}) != len(ranked):
        raise ValueError('Repeated candidate action')
    ranked.sort(key=lambda r: r[:3], reverse=True)
    if quality_and_tokens:
        # Find a strict quality and token win at the same checkpoint. Never infer
        # paid research usage from retained evidence size or the budget allowance.
        pairs = [(a, b) for a in ranked for b in ranked
                 if a[0] > b[0] and a[1] >= b[1] and a[3] < b[3]]
        if not pairs:
            return None
        def priority(pair):
            a, b = pair
            return a[0], -a[3], a[0] - b[0], b[3] - a[3]
        top = max(map(priority, pairs))
        winners = [p for p in pairs if priority(p) == top]
        if len(winners) != 1:
            return None
        chosen, rejected = winners[0]
    else:
        chosen, rejected = ranked[0], ranked[-1]
        if chosen[0] == ranked[1][0] or chosen[1] < rejected[1]:
            return None
    best = [{'role': 'assistant', 'content': chosen[2]}]
    worst = [{'role': 'assistant', 'content': rejected[2]}]
    return {'messages': messages + best}, {'prompt': messages, 'chosen': best, 'rejected': worst}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split-file', type=Path, default=Path(__file__).resolve().parents[1] /
                        'data/benchmarks/deep_research_gym/splits.json')
    parser.add_argument('--quality-and-tokens', action='store_true',
                        help='Require higher judged Overall and fewer measured paid research tokens')
    args = parser.parse_args()
    split = json.loads(args.split_file.read_text())
    groups = [set(map(str, split[key])) for key in ('train', 'val', 'test')]
    if any(group & other for i, group in enumerate(groups) for other in groups[i + 1:]):
        raise ValueError('Overlapping query splits')
    sets = {str(q): s for s, key in [('train', 'train'), ('dev', 'val')] for q in split[key]}
    # The pilot predates the split and is separately reserved by the clean runner.
    from complete_study import PILOT
    for q in PILOT['drg']:
        sets.pop(str(q), None)
    files = {}
    seen = set()
    for line in args.input.read_text().splitlines():
        r = json.loads(line)
        group = sets.get(str(r['query_id']))
        if not group:
            raise ValueError('Unapproved or evaluation query')
        state = hashlib.sha256(json.dumps(r['messages'], sort_keys=True).encode()).digest()
        if state in seen:
            raise ValueError('Duplicate checkpoint')
        seen.add(state)
        rows = training_rows(r, quality_and_tokens=args.quality_and_tokens)
        if rows:
            for name, row in zip(('oai', 'dpo_v2'), rows):
                files.setdefault(f'{name}_{group}.jsonl', []).append(json.dumps(row))
    if len(files) != 4:
        raise ValueError('Need eligible train and dev examples before exporting')
    args.output.mkdir(parents=True, exist_ok=False)
    for name, lines in files.items():
        (args.output / name).write_text('\n'.join(lines) + '\n')
        print(name, len(lines))


if __name__ == '__main__':
    main()
