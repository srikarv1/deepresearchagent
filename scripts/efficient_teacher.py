"""Build BC and DPO retention targets offline from an existing Gym teacher corpus."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from support_teacher import CACHE, COLAB, V2Q, page_key, parse_keep, pool_ids, tokens, with_keep


def minimum_cover(pages, costs, original, redundancy):
    """Minimize retained tokens while preserving each attainable support requirement."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    ids = list(pages)
    points = sorted(set().union(*pages.values()))
    if not points:
        return original
    matrix = np.array([[p in pages[i] for i in ids] for p in points], dtype=float)
    required = np.minimum(matrix.sum(axis=1), redundancy)
    res = milp([costs[i] for i in ids], integrality=np.ones(len(ids)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(matrix, required, np.inf), options={'mip_rel_gap': 0})
    if not res.success:
        raise ValueError(f'Could not solve evidence selection: {res.message}')
    keep = {i for i, bit in zip(ids, res.x) if bit > 0.5}
    counts = Counter(p for i in keep for p in pages[i])
    if any(counts[p] < n for p, n in zip(points, required)):
        raise ValueError('Solver returned an infeasible evidence selection')
    # Avoid changing a label purely because the solver broke a tie differently.
    if sum(costs[i] for i in original) == sum(costs[i] for i in keep):
        old = Counter(p for i in original for p in pages[i])
        if all(old[p] >= n for p, n in zip(points, required)):
            return original
    return keep


def read_rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def build(args):
    states = {}
    for r in read_rows(args.states):
        if r['prompt'] in states:
            raise ValueError('Ambiguous checkpoint prompt in source states')
        states[r['prompt']] = r
    cache = {r['key']: set(r['supported']) for r in read_rows(args.cache)}
    outputs = {}
    seen_queries = set()
    for split in ('train', 'dev'):
        comparisons = defaultdict(list)
        for pair in read_rows(args.teacher / f'dpo_v2_{split}.jsonl'):
            comparisons[pair['prompt'][-1]['content']].extend([pair['chosen'][0], pair['rejected'][0]])
        bc, dpo, audit, queries = [], [], [], set()
        for row in read_rows(args.teacher / f'oai_{split}.jsonl'):
            system, user, action = row['messages']
            prompt = user['content']
            state = states[prompt]
            q = state['query_id']
            queries.add(q)
            raw = args.rollouts / state['run_id'] / 'gpt_researcher' / f'{q}.json'
            evidence = json.loads(raw.read_text())['evidence']
            pool = pool_ids(prompt)
            content = {i: evidence[i]['content'] for i in pool}
            pages = {i: cache[page_key(q, t)] for i, t in content.items()}
            costs = {i: tokens(t) for i, t in content.items()}
            original = parse_keep(action['content'], pool)
            keep = minimum_cover(pages, costs, original, args.redundancy)

            def metrics(mask):
                return len(set().union(*(pages[i] for i in mask))), sum(costs[i] for i in mask)

            supported, retained = metrics(keep)
            old_support, old_tokens = metrics(original)
            audit.append((old_support, supported, old_tokens, retained))
            chosen = {'role': 'assistant', 'content': with_keep(action['content'], keep, pool)}
            bc.append({'messages': [system, user, chosen]})
            # Use logged or teacher alternatives from this checkpoint. Compare only KEEP:
            # all other decisions in the action are identical across the pair.
            eligible = []
            for alt in [*comparisons[prompt], {'content': state['completion']}, action]:
                mask = parse_keep(alt['content'], pool)
                other_support, other_tokens = metrics(mask)
                if supported and other_support <= supported and other_tokens >= retained and (
                        other_support < supported or other_tokens > retained):
                    eligible.append((other_support, -other_tokens, sorted(mask)))
            if eligible:
                rejected = with_keep(action['content'], set(min(eligible)[2]), pool)
                dpo.append({'prompt': [system, user], 'chosen': [chosen],
                            'rejected': [{'role': 'assistant', 'content': rejected}]})
        if not bc or not dpo or queries & seen_queries:
            raise ValueError('Require nonempty BC/DPO splits with disjoint questions')
        seen_queries.update(queries)
        outputs[f'oai_{split}'], outputs[f'dpo_v2_{split}'] = bc, dpo
        print(split, 'queries', len(queries), 'BC', len(bc), 'DPO', len(dpo),
              'mean old/new covered points and estimated evidence tokens', list(map(mean, zip(*audit))))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in outputs.items():
        (args.output / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--redundancy', type=int, required=True, help='Required supporting pages per key point, when available')
    p.add_argument('--teacher', type=Path, default=COLAB)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--states', type=Path, default=V2Q)
    args = p.parse_args()
    if args.redundancy < 1:
        p.error('redundancy must be positive')
    build(args)
