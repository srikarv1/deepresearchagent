"""Build BC and DPO retention targets offline from an existing Gym teacher corpus.

The default target (``coverage``) values every supporting page of a key point,
each one less than the last (sum over key points of log2(1 + supporting pages)),
within the context budget stated in the checkpoint's own prompt. Pages that
support nothing are dropped. On fully labelled training rollouts, a key point
backed by more kept pages is more likely to be reported, so the smallest set
that covers each point (``minimum``) lowers expected recall. ``minimum`` is kept
for ablations only.

Only KEEP changes. ALLOC and DECISION are copied from the logged action, so
neither target teaches a policy when to stop or lowers its research spend.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean

from support_teacher import CACHE, COLAB, V2Q, page_key, parse_keep, pool_ids, tokens, with_keep


def coverage_value(pages, mask):
    """Diminishing-return support: sum over key points of log2(1 + supporting pages)."""
    counts = Counter(p for i in mask for p in pages[i])
    return sum(math.log2(1 + n) for n in counts.values())


def context_budget(prompt):
    """The evidence allowance the policy is shown at this checkpoint."""
    found = re.search(r'\| context budget (\d+) \|', prompt)
    if not found or int(found[1]) <= 0:
        raise ValueError('Checkpoint prompt has no context budget')
    return int(found[1])


def budgeted_coverage(pages, costs, original, budget):
    """Greedily add the page with the most added support per token while it fits
    ``budget``. The result is never worse than the best single page that fits.
    Falls back to the original selection when no page supports a key point."""
    def add(counts, i):
        return sum(math.log2((2 + counts[p]) / (1 + counts[p])) for p in pages[i])

    if not any(pages.values()):
        return original
    keep, used, counts = set(), 0, Counter()
    while True:
        fits = [i for i in pages if i not in keep and pages[i] and used + costs[i] <= budget]
        if not fits:
            break
        best = max(fits, key=lambda i: (add(counts, i) / costs[i], i))
        keep.add(best)
        used += costs[best]
        counts.update(pages[best])
    single = max((i for i in pages if pages[i] and costs[i] <= budget),
                 key=lambda i: (len(pages[i]), -costs[i], i), default=None)
    if single is not None and coverage_value(pages, {single}) > coverage_value(pages, keep):
        keep = {single}
    return keep or original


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
            if args.objective == 'minimum':
                budget = None
                keep = minimum_cover(pages, costs, original, args.redundancy)
            else:
                budget = context_budget(prompt)
                keep = budgeted_coverage(pages, costs, original, budget)

            def metrics(mask):
                value = (len(set().union(*(pages[i] for i in mask))) if budget is None
                         else round(coverage_value(pages, mask), 9))
                return value, sum(costs[i] for i in mask)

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
                if budget is not None:
                    # Same allowance for both sides: prefer more support, never fewer tokens.
                    if supported and other_tokens <= budget and other_support < supported:
                        eligible.append((other_support, -other_tokens, sorted(mask)))
                elif supported and other_support <= supported and other_tokens >= retained and (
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
              f'mean old/new {args.objective} value and old/new estimated evidence tokens', list(map(mean, zip(*audit))))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in outputs.items():
        (args.output / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--objective', choices=('coverage', 'minimum'), default='coverage',
                   help='coverage: diminishing-return support within the prompt budget; minimum: fewest tokens (ablation)')
    p.add_argument('--redundancy', type=int, help='minimum only: required supporting pages per key point, when available')
    p.add_argument('--teacher', type=Path, default=COLAB)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--states', type=Path, default=V2Q)
    args = p.parse_args()
    if args.objective == 'minimum' and (args.redundancy is None or args.redundancy < 1):
        p.error('--objective minimum needs a positive --redundancy')
    if args.objective == 'coverage' and args.redundancy is not None:
        p.error('--redundancy applies only to --objective minimum')
    build(args)
