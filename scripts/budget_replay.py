#!/usr/bin/env python3
"""Exact-budget replay: one research run, every budget below it.

A run made with a generous budget (``BUDGET=200000 bash scripts/sol_budget.sh``)
records every sub-query, the tokens each one cost, every evidence item with its
embedding, what the method kept round by round, and the learnings. For a smaller
total budget B this script rebuilds what the same run would have handed the
writer had research stopped at B, then writes the report under a hard cap so
that research + report prompt + report output <= B exactly:

  1. Research prefix: the plan, then sub-queries in the order they ran, as long
     as research tokens + report prompt + REPORT_OUTPUT_TOKENS still fit in B.
  2. Writer context: the fork's ``build_final_context`` (the live code) over the
     items the method had retained after those sub-queries and the learnings
     they produced, trimmed only if it does not fit.
  3. Report: the fork's writer with max_tokens = what is left of B.

Every budget point of a query reuses the same research, so differences between
budgets come from the budget, not from new search results.

    python scripts/budget_replay.py check runs/gym_sol_budget200/extractive
    python scripts/budget_replay.py plan  runs/gym_sol_budget200/extractive --budgets 100000 150000
    python scripts/budget_replay.py write runs/gym_sol_budget200/extractive --budgets 100000 150000 \\
        --out runs/gym_sol_replay            # paid: one writer call per (query, budget)

``check`` (free) rebuilds each run's own writer context from the saved pieces at
its own budget and compares it with the context the run actually used; trust
``plan``/``write`` only for runs that match. ``plan`` (free) prints the cut
points. ``write`` saves each report as a run directory
``<out>_b<K>/<arm>/<query>-s0`` that ``scripts/sol_budget_judge.sh`` and
``scripts/budget_table.py`` read like any other run (set ``--out`` so that
``<out>_b150`` matches what the judge script expects, e.g. runs/gym_sol_budget
gives runs/gym_sol_budget_b150 → use BUDGET-style roots below).

The writer context is rebuilt with the limits the source run's writer used
(``final_stats.writer_context``: its word cap and per-item cut), so runs made
with an uncapped writer (scripts/clean_run.sh) rebuild exactly too; runs
without that record use the fork's defaults, as before.

``--rule fill`` (default ``fit``) ends every run at the budget itself, for
comparing methods at exactly the same total spend (research + writer input +
report) from research done once with a larger budget:

  1. Stop: research stops where the live stopping rule would stop it (research
     + the method's untrimmed writer context + report prompt + report still fit).
  2. Run past: one more sub-query is taken if research + report prompt +
     report still fit with it, as a run that crossed the budget during that
     step, and the writer context is then trimmed to what is left; but only if
     that still leaves the writer at least the context it had before the step
     (so the writer is never starved by the extra step).
  3. Fill: if the method's own context is smaller than what is left, the room
     is filled with the evidence it dropped from the sub-queries run so far,
     most relevant to the question first (the last item cut to fit), and the
     filled tokens are recorded (``filled_tokens``), so every result shows how
     much of the writer context was not the method's own choice.
  4. Report: ``--report-tokens`` are reserved for the report and its output is
     capped at what is left. Reserve close to the real report length (about
     7,500 for the clean study's 3,000-word reports) so totals land just under
     the budget; the 12,000 default leaves a few thousand tokens unused.

    python scripts/budget_replay.py plan runs/clean_drb_all/equal_200k/dpo \\
        --budgets 100000 150000 --rule fill --report-tokens 7500
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPORT_OUTPUT_TOKENS = 12_000  # the live hard cap's report_max_output_tokens at 150K
# Word cap for runs whose writer context was uncapped (clean_run.sh) and recorded none.
UNCAPPED_WORDS = 10_000_000
LEARNING_RE = re.compile(r"\[Source: ([^\]]*)\]\s*$")


@dataclass
class Item:
    item_id: str
    source_url: str
    content: str
    retrieval_round: int
    tree_depth: int
    embedding: Any
    subquery: str


def _dr():
    import gpt_researcher.skills.deep_research as dr
    return dr


def uses_embeddings(policy: str | None) -> bool:
    """policy.needs_embeddings of the fork's orchestration policy ``policy``."""
    from gpt_researcher.orchestration.policies import build_policy
    try:
        pol = build_policy(policy or "legacy")
    except Exception:
        return True
    return bool(pol is not None and getattr(pol, "needs_embeddings", False))


def load(run_dir: Path) -> dict:
    qid = run_dir.name.split("-s")[0]
    raw = json.loads((run_dir / "gpt_researcher" / f"{qid}.json").read_text(encoding="utf-8"))
    stats = json.loads((run_dir / "trajectories" / f"{qid}.json").read_text(encoding="utf-8"))["final_stats"]
    z = np.load(run_dir / "gpt_researcher" / f"{qid}_emb.npz", allow_pickle=False)
    # The live writer context ranks by embeddings only when the method computes
    # them during the run (policy.needs_embeddings); otherwise every item had
    # none and the vectors in the npz were added afterwards.
    live_emb = uses_embeddings((stats.get("orchestration") or {}).get("GR_ORCHESTRATOR"))
    all_vec = {str(i): z["vectors"][k].tolist() for k, i in enumerate(z["ids"])} if "ids" in z.files else {}
    vec = all_vec if live_emb else {}
    items = {
        iid: Item(iid, e["source_url"], e["content"], int(e.get("retrieval_round") or 0),
                  int(e.get("tree_depth") or 0), vec.get(iid), e.get("source_subquery") or "")
        for iid, e in raw["evidence"].items()
    }
    return dict(qid=qid, raw=raw, stats=stats, items=items, all_vec=all_vec,
                rank_query_emb=z["query"][0].tolist() if "query" in z.files else None,
                query_emb=z["query"][0].tolist() if live_emb and "query" in z.files else None,
                subq_emb=[v.tolist() for v in z["subquestions"]] if live_emb and "subquestions" in z.files else [])


def split_learnings(final_context: str) -> list[str]:
    """The learnings at the head of the saved writer context (before the first
    'Source: ' item), one per line, as the run passed them to the writer."""
    head = final_context.split("\nSource: ", 1)[0] if not final_context.startswith("Source: ") else ""
    return [line for line in head.split("\n") if line.strip()]


def units(stats: dict) -> tuple[int, list[int], int, list[int]]:
    """(plan tokens, tokens of each sub-query in run order, report tokens,
    sub-queries per round) from the call log; a round starts at its
    deep_search_query_gen call."""
    tok = lambda c: c.get("input_tokens", 0) + c.get("output_tokens", 0)
    plan, out, unit, report, per_round = 0, [], 0, 0, []
    for c in stats["llm_calls"]:
        tag = c.get("usage_tag")
        if tag == "report_generation":
            report += tok(c)
        elif tag == "deep_research_plan":
            plan += tok(c)
        elif tag == "orchestrator" and out and not unit:
            # A checkpoint's orchestrator call decides on the step just finished:
            # it belongs to that step, not to the next round's first step.
            out[-1] += tok(c)
        else:
            if tag == "deep_search_query_gen":
                per_round.append(0)
            unit += tok(c)
            if tag == "deep_process_results":
                out.append(unit)
                unit = 0
                if not per_round:
                    per_round.append(0)
                per_round[-1] += 1
    return plan, out, report, [n for n in per_round if n]


def prefix_tags(stats: dict, n_units: int) -> dict[str, dict[str, int]]:
    """Input / output tokens per usage tag of the plan and the first ``n_units``
    research steps (the calls ``units`` counts for them), without the report."""
    tags: dict[str, dict[str, int]] = {}
    done = 0

    def add(c: dict) -> None:
        row = tags.setdefault(c.get("usage_tag") or "unspecified", {"input": 0, "output": 0})
        row["input"] += int(c.get("input_tokens", 0) or 0)
        row["output"] += int(c.get("output_tokens", 0) or 0)

    unit_open = False
    for c in stats["llm_calls"]:
        tag = c.get("usage_tag")
        if tag == "report_generation":
            continue
        if tag == "deep_research_plan":
            add(c)
            continue
        if tag == "orchestrator" and done and not unit_open:
            if done <= n_units:
                add(c)
            continue
        if done >= n_units:
            break
        add(c)
        unit_open = True
        if tag == "deep_process_results":
            done += 1
            unit_open = False
    return tags


def subquery_order(raw: dict, items: dict[str, Item], per_round: list[int] | None = None) -> list[set[str]]:
    """The search queries of each research step, in run order. A step (one
    deep_process_results call) runs several search queries; within a round the
    search-query groups, in the order their evidence first appears, are split
    evenly over that round's steps (``per_round`` from the call log)."""
    steps: list[set[str]] = []
    for k, r in enumerate(raw["rounds"]):
        groups: list[str] = []
        for iid in r["new_item_ids"]:
            sq = items[iid].subquery if iid in items else ""
            if sq and sq not in groups:
                groups.append(sq)
        n = (per_round[k] if per_round and k < len(per_round) else len(groups)) or 1
        size = len(groups) / n
        steps += [set(groups[int(round(j * size)):int(round((j + 1) * size))]) for j in range(n)]
    return steps


def state_after(run: dict, n_units: int) -> tuple[list[Item], list[str], list[str]]:
    """Retained items and learnings had research stopped after ``n_units`` sub-queries."""
    raw, items = run["raw"], run["items"]
    order = subquery_order(raw, items, units(run["stats"])[3])
    kept_sq = set().union(*order[:n_units]) if n_units else set()
    retained: dict[str, Item] = {}
    for r in raw["rounds"]:
        new = [i for i in r["new_item_ids"] if i in items]
        if not any(items[i].subquery in kept_sq for i in new):
            break
        keep = set(r["retained_ids"])
        retained = {i: items[i] for i in raw["evidence"] if i in keep and (i not in new or items[i].subquery in kept_sq)}
    urls = {it.source_url for it in retained.values()} | {it.source_url for it in items.values() if it.subquery in kept_sq}
    learnings = [l for l in split_learnings(raw.get("final_context") or "")
                 if not LEARNING_RE.search(l) or LEARNING_RE.search(l).group(1) in urls]
    return list(retained.values()), learnings, order


def writer_limits(stats: dict, default_words: int, default_item_words: int) -> tuple[int, int]:
    """(word cap, per-item word cut) the source run's writer context was built
    with: ``final_stats.writer_context`` when the run recorded it (0 = no
    per-item cut), else the fork's defaults and the run's GR_FINAL_ITEM_MAX_WORDS."""
    wc = stats.get("writer_context") or {}
    orch = stats.get("orchestration") or {}
    item_env = str(orch.get("GR_FINAL_ITEM_MAX_WORDS") or "").strip()
    item_words = int(item_env) if item_env.lstrip("-").isdigit() else default_item_words
    if isinstance(wc.get("item_max_words"), int):
        item_words = wc["item_max_words"]
    if isinstance(wc.get("word_cap"), int) and wc["word_cap"] > 0:
        words = wc["word_cap"]
    elif "writer_max_input_tokens" in wc:  # uncapped writer: no word cap was needed
        words = UNCAPPED_WORDS
    else:
        words = default_words
    return int(words), int(item_words)


def run_limits(run: dict) -> tuple[int, int]:
    dr = _dr()
    return writer_limits(run["stats"], dr.MAX_CONTEXT_WORDS, dr.DEFAULT_ITEM_MAX_WORDS)


def context_for(run: dict, retained: list[Item], learnings: list[str], max_words: int) -> list[str]:
    _, item_words = run_limits(run)
    ctx, _ = _dr().build_final_context(learnings, retained, query_embedding=run["query_emb"],
                                       subquestion_embeddings=run["subq_emb"], max_words=max_words,
                                       item_max_words=item_words)
    return ctx


def choose_steps(research: list[int], kept: list[int], budget: int, fixed: int, report: int,
                 available: list[int] | None = None) -> dict:
    """The ``--rule fill`` cut from per-step numbers (index k = after k+1 sub-queries):
    ``research[k]`` research tokens so far, ``kept[k]`` tokens of the method's own
    untrimmed writer context, ``available[k]`` (optional) that plus the tokens of
    the evidence it dropped. Returns the number of sub-queries, whether the last
    one ran past the stop, and the room left for the writer context (<= 0:
    nothing fits).

    Run past is skipped only when it would leave the writer less context than it
    had before the step and staying can still reach the budget by filling with
    dropped evidence; otherwise the run would end short of the budget."""
    n = 0
    for k in range(len(research)):  # 1. the live stopping rule
        if research[k] + fixed + kept[k] + report > budget:
            break
        n = k + 1
    ran_past = False
    if n < len(research):  # 2. run past, unless filling can reach the budget without shrinking the writer
        room_next = budget - research[n] - fixed - report
        before = kept[n - 1] if n else 0
        room_here = budget - research[n - 1] - fixed - report if n else 0
        # Without ``available``, assume staying can be filled (never starve the writer).
        can_fill_here = bool(n) and (available is None or available[n - 1] >= room_here)
        if room_next > 0 and (room_next >= before or not can_fill_here):
            n, ran_past = n + 1, True
    n = max(n, 1) if research else 0
    room = budget - research[n - 1] - fixed - report if n else budget - fixed - report
    return dict(n=n, ran_past=ran_past, room=room)


def _cos(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na and nb else 0.0


def dropped_items(run: dict, n_units: int, retained: list[Item], order: list[set[str]]) -> list[Item]:
    """Evidence found by the first ``n_units`` sub-queries that the method did
    not keep, most relevant to the question first (retrieval order on ties)."""
    found = set().union(*order[:n_units]) if n_units else set()
    kept_ids = {i.item_id for i in retained}
    pos = {iid: k for k, iid in enumerate(run["raw"]["evidence"])}
    out = [it for iid, it in run["items"].items() if it.subquery in found and iid not in kept_ids]
    q = run.get("rank_query_emb")
    return sorted(out, key=lambda it: (-_cos(q, run.get("all_vec", {}).get(it.item_id)), pos.get(it.item_id, 0)))


def trim_to_fit(run: dict, retained: list[Item], learnings: list[str], room: int,
                start_words: int) -> tuple[list[str], int]:
    """The largest writer context, rebuilt under a word cap so it keeps the
    method's ranking, whose tokens fit in ``room`` (binary search on the cap)."""
    dr = _dr()
    lo, hi, best = 0, max(0, start_words), ([], 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        ctx = context_for(run, retained, learnings, mid)
        t = dr._count_tokens(dr._context_text(ctx))
        if t <= room:
            best, lo = (ctx, t), mid + 1
        else:
            hi = mid - 1
    return best


def plan_cut_fill(run: dict, budget: int, report_tokens: int) -> dict:
    """``--rule fill``: stop, run past, fill (see the module docstring), so the
    run ends at the budget whenever the saved research and evidence allow it."""
    dr = _dr()
    plan, sq_tokens, _, _ = units(run["stats"])
    fixed = dr.REPORT_PROMPT_FIXED_TOKENS + 2 * dr._count_tokens(run["raw"]["query"])
    words_cap, _ = run_limits(run)
    research = [plan + sum(sq_tokens[:k + 1]) for k in range(len(sq_tokens))]
    states, kept = [], []
    for k in range(len(sq_tokens)):
        retained, learnings, order = state_after(run, k + 1)
        ctx = context_for(run, retained, learnings, words_cap)
        states.append((retained, learnings, order, ctx))
        kept.append(dr._count_tokens(dr._context_text(ctx)))
    item_tokens: dict[str, int] = {}

    def dropped_tokens(k: int) -> int:
        retained, _, order, _ = states[k]
        total = 0
        for it in dropped_items(run, k + 1, retained, order):
            if it.item_id not in item_tokens:
                item_tokens[it.item_id] = dr._count_tokens(dr.DeepResearchSkill._format_item(it.source_url, it.content))
            total += item_tokens[it.item_id]
        return total

    # Only the live stop point's dropped evidence matters (choose_steps reads available[stop - 1]).
    stop = 0
    for k in range(len(research)):
        if research[k] + fixed + kept[k] + report_tokens > budget:
            break
        stop = k + 1
    available = list(kept)
    if stop:
        available[stop - 1] = kept[stop - 1] + dropped_tokens(stop - 1)
    pick = choose_steps(research, kept, budget, fixed, report_tokens, available)
    n, room = pick["n"], pick["room"]
    if not n or room <= 0:
        return {}
    retained, learnings, order, ctx = states[n - 1]
    ctx_tokens, own_tokens = kept[n - 1], kept[n - 1]
    trimmed, filled, n_filled = False, 0, 0
    if ctx_tokens > room:  # trim the method's own context, keeping its ranking
        trimmed = True
        ctx, ctx_tokens = trim_to_fit(run, retained, learnings, room, len(dr._context_text(ctx).split()))
    ctx = list(ctx)
    # Top up what is left: first the method's own kept items the trim left out
    # (whole pages are dropped by the word cap, so a large one leaves a gap),
    # then the evidence it dropped; the last item is cut to fit.
    in_ctx = set(ctx)
    q, vec = run.get("rank_query_emb"), run.get("all_vec", {})
    own_left = sorted((it for it in retained
                       if dr.DeepResearchSkill._format_item(it.source_url, it.content) not in in_ctx),
                      key=lambda it: -_cos(q, vec.get(it.item_id)))
    candidates = [(it, True) for it in own_left] + [(it, False) for it in dropped_items(run, n, retained, order)]
    for it, own in candidates:
        left = room - ctx_tokens
        if left <= 50:
            break
        text = dr.DeepResearchSkill._format_item(it.source_url, it.content)
        t = dr._count_tokens(text)
        if t > left:  # cut the item to what is left
            body = it.content.split()
            body = body[:max(0, int(len(body) * left / t * 0.95))]
            text = dr.DeepResearchSkill._format_item(it.source_url, " ".join(body))
            t = dr._count_tokens(text)
            if not body or t > left:
                continue
        ctx.append(text)
        ctx_tokens += t
        if not own:
            filled += t
            n_filled += 1
    own_tokens = ctx_tokens - filled
    return dict(rule="fill", n_units=n, of_units=len(sq_tokens), ran_past=pick["ran_past"],
                research_tokens=research[n - 1], context=ctx, context_tokens=ctx_tokens,
                own_context_tokens=own_tokens, filled_tokens=filled, n_filled_items=n_filled,
                trimmed=trimmed, fixed_tokens=fixed, report_reserve=report_tokens,
                max_output=budget - research[n - 1] - fixed - ctx_tokens,
                n_retained=len(retained), n_learnings=len(learnings), steps_match=len(order) == len(sq_tokens))


def plan_cut(run: dict, budget: int) -> dict:
    dr = _dr()
    plan, sq_tokens, _, per_round = units(run["stats"])
    fixed = dr.REPORT_PROMPT_FIXED_TOKENS + 2 * dr._count_tokens(run["raw"]["query"])
    words_cap, _ = run_limits(run)
    # Research continues while the untrimmed writer context still fits (the live
    # rule with report_reserve auto); only when even the first step does not fit
    # is the context trimmed (the live hard cap).
    chosen = None
    for n in range(1, len(sq_tokens) + 1):
        research = plan + sum(sq_tokens[:n])
        retained, learnings, order = state_after(run, n)
        ctx = context_for(run, retained, learnings, words_cap)
        ctx_tokens = dr._count_tokens(dr._context_text(ctx))
        if research + fixed + ctx_tokens + REPORT_OUTPUT_TOKENS > budget:
            break
        chosen = (n, research, retained, learnings, order, ctx, ctx_tokens, False)
    if chosen is None:
        research = plan + sq_tokens[0] if sq_tokens else plan
        retained, learnings, order = state_after(run, 1)
        room = budget - research - fixed - REPORT_OUTPUT_TOKENS
        if room <= 0:
            return {}
        words = words_cap
        ctx = context_for(run, retained, learnings, words)
        ctx_tokens = dr._count_tokens(dr._context_text(ctx))
        if words >= UNCAPPED_WORDS:  # start from the context's real length, not the no-cap value
            words = len(dr._context_text(ctx).split())
        while ctx_tokens > room and words > 0:
            words = int(words * room / ctx_tokens * 0.97)
            ctx = context_for(run, retained, learnings, words)
            ctx_tokens = dr._count_tokens(dr._context_text(ctx))
        chosen = (1, research, retained, learnings, order, ctx, ctx_tokens, True)
    n, research, retained, learnings, order, ctx, ctx_tokens, trimmed = chosen
    return dict(n_units=n, of_units=len(sq_tokens), research_tokens=research, context=ctx,
                context_tokens=ctx_tokens, trimmed=trimmed, fixed_tokens=fixed,
                max_output=budget - research - fixed - ctx_tokens, n_retained=len(retained),
                n_learnings=len(learnings), steps_match=len(order) == len(sq_tokens))


def check(run: dict) -> dict:
    dr = _dr()
    stop = run["stats"].get("token_stop") or {}
    words = stop.get("report_context_words") if stop.get("report_context_trimmed") else run_limits(run)[0]
    retained = [run["items"][i] for i in run["raw"]["evidence"] if run["raw"]["evidence"][i].get("was_retained")]
    learnings = split_learnings(run["raw"].get("final_context") or "")
    rebuilt = dr._context_text(context_for(run, retained, learnings, int(words)))
    saved = run["raw"].get("final_context") or ""
    _, sq, _, per_round = units(run["stats"])
    steps = subquery_order(run["raw"], run["items"], per_round)
    full = state_after(run, len(sq))
    same_full = {i.item_id for i in full[0]} == {i.item_id for i in retained}
    return dict(exact=rebuilt == saved, rebuilt_chars=len(rebuilt), saved_chars=len(saved),
                units=len(sq), subqueries=len(steps), per_round=per_round,
                rounds=len(run["raw"]["rounds"]), prefix_full_ok=same_full)


def apply_replay_stats(fs: dict, run: dict, cut: dict, budget: int, report_in: int, report_out: int) -> int:
    """Make a replayed run's final_stats describe the replay, not its source run:
    tokens_by_tag (read by scripts/clean_results.py for Writer in and cost)
    becomes the research prefix plus the new report, and the research_budget /
    usage / writer_context records follow. Returns the run's total tokens."""
    tags = prefix_tags(run["stats"], cut["n_units"])
    tags["report_generation"] = {"input": int(report_in), "output": int(report_out)}
    fs["tokens_by_tag"] = tags
    total = sum(v["input"] + v["output"] for v in tags.values())
    rb = dict(fs.get("research_budget") or {})
    rb.update(total_budget=budget, research_spend=cut["research_tokens"], replay="total budget (scripts/budget_replay.py)")
    fs["research_budget"] = rb
    usage = dict(fs.get("usage") or {})
    usage.update(prompt_tokens=sum(v["input"] for v in tags.values()),
                 completion_tokens=sum(v["output"] for v in tags.values()), total_tokens=total)
    fs["usage"] = usage
    wc = dict(fs.get("writer_context") or {})
    wc.update(context_tokens=cut["context_tokens"], hard_cap_trimmed=bool(cut.get("trimmed")))
    fs["writer_context"] = wc
    return total


async def write_one(run_dir: Path, run: dict, cut: dict, out_dir: Path, budget: int) -> dict:
    from gpt_researcher import GPTResearcher
    from gpt_researcher.utils.token_tracker import TokenTracker

    dr = _dr()
    before = (TokenTracker.total_input_tokens, TokenTracker.total_output_tokens)
    researcher = GPTResearcher(query=run["raw"]["query"], report_type="deep", verbose=False)
    researcher.context = dr._context_text(cut["context"])
    limit = int(getattr(researcher.cfg, "smart_token_limit", 0) or 0)  # as the live hard cap
    researcher.cfg.smart_token_limit = max(1, min(limit, int(cut["max_output"])) if limit else int(cut["max_output"]))
    import time
    t0 = time.perf_counter()
    report = await researcher.write_report()
    writer_s = time.perf_counter() - t0
    used_in = TokenTracker.total_input_tokens - before[0]
    used_out = TokenTracker.total_output_tokens - before[1]
    if not report or not used_out:
        # The writer call failed (no tokens recorded): save nothing, so a rerun retries it.
        raise RuntimeError(f"writer returned no tracked output ({used_in}+{used_out} tokens, "
                           f"{len(str(report or '').split())} words)")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(run_dir, out_dir, ignore=shutil.ignore_patterns("metrics", "judge.log", "exports"))
    traj_path = out_dir / "trajectories" / f"{run['qid']}.json"
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    from adr.eval.importers import _citations
    traj["report"] = {**(traj.get("report") or {}), "article": report, "citations": _citations(report)}
    total = apply_replay_stats(traj["final_stats"], run, cut, budget, used_in, used_out)
    traj["final_stats"]["budget_replay"] = {k: v for k, v in cut.items() if k != "context"} | dict(
        source_run=str(run_dir), report_input_tokens=used_in, report_output_tokens=used_out, final_tokens=total,
        report_max_output_tokens=researcher.cfg.smart_token_limit, report_writer_s=round(writer_s, 2))
    traj_path.write_text(json.dumps(traj, ensure_ascii=False), encoding="utf-8")
    summary_path = out_dir / "metrics" / "summary.json"  # budget_table reads tokens from here
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    src = json.loads((run_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    summary_path.write_text(json.dumps({k: v for k, v in src.items() if k != "official"} | dict(
        mean_tokens=float(total), total_tokens=total, n_with_report=1), indent=2))
    return dict(query=run["qid"], total=total, research=cut["research_tokens"], report_in=used_in, report_out=used_out)


def env_exports(agent_config: Path) -> str:
    """Shell exports of the writer's models and final-context settings from an agent config."""
    import shlex
    import yaml
    cfg = yaml.safe_load(agent_config.read_text())
    lines = [f"export {k}={shlex.quote(str(v))}" for k, v in (cfg.get("env") or {}).items()]
    fc = (cfg.get("orchestration") or {}).get("final_context") or {}
    lines.append(f"export GR_FINAL_CONTEXT={fc.get('mode', 'ranked')} GR_FINAL_LEARNINGS_SHARE={fc.get('learnings_share', 0.2)} "
                 f"GR_FINAL_ITEM_MAX_WORDS={fc.get('item_max_words', 1500)}")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "env":
        print(env_exports(Path(sys.argv[2])))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "plan", "write"))
    ap.add_argument("arm_dir", type=Path)
    ap.add_argument("--budgets", type=int, nargs="+", default=[100_000, 150_000])
    ap.add_argument("--queries", help="comma-separated query ids (default: every run in arm_dir)")
    ap.add_argument("--out", type=Path, help="write: output root prefix; reports go to <out><K>/<arm>/, "
                    "or to the path with {k} replaced by K when it contains {k} (e.g. runs/x/equal_{k}k)")
    ap.add_argument("--rule", choices=("fit", "fill"), default="fit",
                    help="fit: stop while the untrimmed context fits (default); fill: stop, run past, fill to the budget")
    ap.add_argument("--report-tokens", type=int, default=REPORT_OUTPUT_TOKENS,
                    help=f"tokens reserved for the report under --rule fill (default {REPORT_OUTPUT_TOKENS})")
    args = ap.parse_args()
    cut_for = (lambda run, b: plan_cut_fill(run, b, args.report_tokens)) if args.rule == "fill" else plan_cut
    runs = sorted(d for d in args.arm_dir.glob("*-s*") if (d / "gpt_researcher").is_dir())
    if args.queries:
        wanted = set(args.queries.split(","))
        runs = [d for d in runs if d.name.split("-s")[0] in wanted]
    if not runs:
        sys.exit(f"{args.arm_dir}: no runs with a gpt_researcher trajectory")
    if args.mode == "check":
        ok = 0
        for d in runs:
            r = check(load(d))
            ok_steps = r["units"] == r["subqueries"] and len(r["per_round"]) == r["rounds"] and r["prefix_full_ok"]
            ok += ok_steps and r["exact"]
            print(f"{d.name}: context {'MATCH' if r['exact'] else 'DIFFERS'} ({r['rebuilt_chars']} vs {r['saved_chars']} chars); "
                  f"steps per round {r['per_round']} over {r['rounds']} rounds; all steps = saved retained set: {r['prefix_full_ok']}")
        print(f"{ok}/{len(runs)} runs rebuild their own writer context exactly")
        return
    if args.mode == "plan":
        for d in runs:
            run = load(d)
            for b in args.budgets:
                c = cut_for(run, b)
                if not c:
                    print(f"{d.name} B={b // 1000}K: nothing fits")
                    continue
                extra = ""
                if c.get("rule") == "fill":
                    extra = (f"{', ran past' if c['ran_past'] else ''}, own context {c['own_context_tokens']}, "
                             f"filled {c['filled_tokens']} ({c['n_filled_items']} dropped items), "
                             f"total with full report {c['research_tokens'] + c['fixed_tokens'] + c['context_tokens'] + c['report_reserve']}")
                print(f"{d.name} B={b // 1000}K: {c.get('n_units')}/{c.get('of_units')} sub-queries, research "
                      f"{c.get('research_tokens')}, context {c.get('context_tokens')}{' (trimmed)' if c.get('trimmed') else ''}, "
                      f"report max {c.get('max_output')}, retained {c.get('n_retained')}{extra}")
        return
    if not args.out:
        sys.exit("write needs --out")
    import asyncio
    for b in args.budgets:
        for d in runs:
            run = load(d)
            cut = cut_for(run, b)
            if not cut:
                print(f"{d.name} B={b}: nothing fits, skipped")
                continue
            out_root = str(args.out).replace("{k}", str(b // 1000)) if "{k}" in str(args.out) else f"{args.out}{b // 1000}"
            dest = Path(out_root) / args.arm_dir.name / d.name
            traj_path = dest / "trajectories" / f"{run['qid']}.json"
            if traj_path.exists():
                done = json.loads(traj_path.read_text(encoding="utf-8"))
                rec = (done.get("final_stats") or {}).get("budget_replay") or {}
                same = rec.get("n_units") == cut["n_units"] and rec.get("context_tokens") == cut["context_tokens"]
                if same and done.get("report"):
                    if "total_budget" not in ((done["final_stats"].get("research_budget")) or {}):
                        total = apply_replay_stats(done["final_stats"], run, cut, b, rec["report_input_tokens"],
                                                   rec["report_output_tokens"])
                        rec["final_tokens"] = total
                        traj_path.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
                        print(f"{d.name} B={b}: done already (stats updated, total {total})")
                    else:
                        print(f"{d.name} B={b}: done already")
                    continue
                print(f"{d.name} B={b}: cut changed since it was written; writing again")
            try:
                res = asyncio.run(write_one(d, run, cut, dest, b))
            except Exception as exc:  # one failed writer call must not stop the rest
                print(f"{d.name} B={b // 1000}K: FAILED ({type(exc).__name__}: {exc}); rerun to retry", flush=True)
                continue
            print(f"{d.name} B={b // 1000}K: total {res['total']} (research {res['research']}, report "
                  f"{res['report_in']}+{res['report_out']})", flush=True)


if __name__ == "__main__":
    main()
