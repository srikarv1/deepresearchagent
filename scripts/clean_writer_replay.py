"""Replay a clean DRG writer context. The default only prints an offline plan.

Give the saved gpt_researcher/<query>.json, including its sibling trajectories
directory. Use --write-to NEW_DIRECTORY for one writer call on a development
query with the clean run's configured writer environment. No research or judge
calls are made. The original trace remains the control.
"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(raw, stats, count):
    context = raw['final_context']
    if not context or not raw['rounds']:
        raise ValueError('Missing writer context or decisions')
    wc = stats['writer_context']
    if wc['hard_cap_trimmed'] or wc['writer_max_input_tokens'] != 250000:
        raise ValueError('Requires an untrimmed clean writer trace')
    retained = set(raw['rounds'][-1]['decision']['kept_item_ids'])
    relevance = {}
    for step in raw['rounds']:
        meta = step['decision']['meta']
        index = meta['feature_names'].index('rho')
        relevance.update({k: v[index] for k, v in meta['features'].items()})
    discarded = set(raw['evidence']) - retained
    if discarded - relevance.keys():
        raise ValueError('Missing saved relevance for discarded items')
    selected = sorted(discarded, key=lambda k: (-relevance[k], k))[:count]
    for key in selected:
        item = raw['evidence'][key]
        context += f"\n\n{item['content']}\n[Source: {item['source_url']}]"
    return context, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--restore', type=int, default=3)
    parser.add_argument('--write-to', type=Path)
    args = parser.parse_args()
    if args.restore < 0:
        parser.error('--restore must be nonnegative')
    raw = json.loads(args.trace.read_text())
    q = args.trace.stem
    run = args.trace.parent.parent
    traj = json.loads((run / 'trajectories' / args.trace.name).read_text())
    stats = traj['final_stats']
    context, ids = prepare(raw, stats, args.restore)
    manifest = dict(query=q, source_context_sha256=digest(raw['final_context']),
                    context_sha256=digest(context), added_ids=ids,
                    control_report_sha256=digest(traj['report']['article']))
    if args.write_to:
        repo = Path(__file__).resolve().parents[1]
        splits = json.loads((repo / 'data/benchmarks/deep_research_gym/splits.json').read_text())
        if q not in set(map(str, splits['val'])):
            parser.error('Writer comparison requires a saved validation query')
        import yaml
        import tiktoken
        writer_cfg = yaml.safe_load((repo / 'configs/agents/gpt_researcher_gym_gptsol.yaml').read_text())
        os.environ.update(writer_cfg['env'], GR_REPORT_WORDS='3000', GR_REPORT_REWRITE='0',
                          GR_REPORT_WORDS_TOL='0.10', GR_WRITER_MAX_INPUT_TOKENS='250000')
        calls = [c for c in stats['llm_calls'] if c['usage_tag'] == 'report_generation']
        if len(calls) != 1 or calls[0]['model'] != os.environ['SMART_LLM'].split(':', 1)[1]:
            parser.error('Writer model or call count differs from clean control')
        if len(tiktoken.get_encoding('o200k_base').encode_ordinary(context)) + 1500 > 250000:
            parser.error('Restored evidence exceeds the writer guard')
        from complete_study import environment
        source = Path(os.environ.get('STUDY_SOURCE', repo))
        env = environment(source)
        os.environ.update(env)
        sys.path.insert(0, env['ADR_GR_DIR'])
        from gpt_researcher import GPTResearcher
        args.write_to.mkdir(parents=True, exist_ok=False)
        writer = GPTResearcher(query=raw['query'], report_type='deep', verbose=False)
        writer.context = context
        report = asyncio.run(writer.write_report())
        manifest['report_sha256'] = digest(report)
        (args.write_to / 'report.md').write_text(report)
        (args.write_to / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
