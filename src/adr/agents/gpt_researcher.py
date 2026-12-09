"""gpt-researcher deep research mode as a harness agent.

Runs the instrumented gpt-researcher fork (WilliamOdinson/gpt-researcher, main)
in ``report_type="deep"`` and converts its trajectory into the harness
``Trajectory`` so the same exporters, judges, and ``adr compare`` apply.

gpt-researcher owns its own LLM and retrieval stack, so ``ctx.llm`` and
``ctx.search`` are not called. Cost is read from gpt-researcher's
``TokenTracker`` / ``LatencyTracker`` (API-returned usage, not tiktoken
estimates) and written into the harness ``CostMeter`` so local metrics work.
``final_stats.cost_source`` records this so it is not mistaken for
harness-metered numbers.

Config keys (configs/agents/gpt_researcher_{bench,gym,browsecomp_plus}.yaml, one per dataset):

  repo_path        path to the fork; if null, resolved via ADR_GR_DIR,
                   third_party/gpt-researcher, or a sibling clone
  depth            DEEP_RESEARCH_DEPTH
  breadth          DEEP_RESEARCH_BREADTH
  concurrency      DEEP_RESEARCH_CONCURRENCY
  scraper          SCRAPER (bs | browser | tavily_extract | firecrawl)
  retriever        RETRIEVER (tavily | brave | custom | ...); ``custom`` +
                   env RETRIEVER_ENDPOINT targets ``adr serve-retriever`` for
                   BrowseComp-Plus, whose bcp:// hits are collected into
                   final_stats["retrieved_docids"]
  max_search_results_per_query
  orchestration    the fork's orchestration policy and its knobs as typed
                   YAML (see _ORCH_ENV_MAP for the GR_* variable behind each
                   key). These are the run's defaults: an explicit GR_*
                   variable already in the environment wins, which is how
                   scripts/sweep_policies.sh and `adr rollouts` vary the policy
                   without editing the file; every such override is logged
                   and the effective values land in final_stats["orchestration"]
  env              extra env vars to set before import (dict); always applied,
                   so a GR_* here overrides both the shell and `orchestration`
  trajectory_dir   where gpt-researcher writes trajectory_*.json / _emb.npz
  keep_trajectory_files  copy gpt-researcher's files into the run dir
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from adr.agents.base import AgentContext, ResearchAgent
from adr.core.state import ResearchState
from adr.eval.latency import latency_breakdown, union_seconds
from adr.core.types import (
    ActionType,
    Evidence,
    OrchestratorAction,
    Report,
    ResearchTask,
    Subtask,
    TokenUsage,
    Trajectory,
)
from adr.eval.browsecomp_plus_prompts import QUERY_TEMPLATE_NO_GET_DOCUMENT
from adr.eval.repos import find_gpt_researcher
from adr.tools.browsecomp_plus import docids_from_urls

_URL = re.compile(r"https?://[^\s\]\)>]+")

_ENV_MAP = {
    "depth": "DEEP_RESEARCH_DEPTH",
    "breadth": "DEEP_RESEARCH_BREADTH",
    "concurrency": "DEEP_RESEARCH_CONCURRENCY",
    "scraper": "SCRAPER",
    "retriever": "RETRIEVER",
    "max_search_results_per_query": "MAX_SEARCH_RESULTS_PER_QUERY",
    "max_scraper_workers": "MAX_SCRAPER_WORKERS",
}

_log = logging.getLogger(__name__)

# `orchestration:` section of the agent config -> the fork's GR_* variables
# (gpt_researcher/orchestration/policies.py, features.py, typesafe.py).
# Dotted keys are nested mappings in the YAML.
_ORCH_ENV_MAP = {
    "policy": "GR_ORCHESTRATOR",
    "context_budget_tokens": "GR_CONTEXT_BUDGET_TOKENS",
    "stop_total_tokens": "GR_STOP_TOTAL_TOKENS",
    "report_reserve_tokens": "GR_REPORT_RESERVE_TOKENS",
    "stop_hard_cap": "GR_STOP_HARD_CAP",
    "final_context.mode": "GR_FINAL_CONTEXT",
    "final_context.learnings_share": "GR_FINAL_LEARNINGS_SHARE",
    "final_context.item_max_words": "GR_FINAL_ITEM_MAX_WORDS",
    "feature_tau": "GR_FEAT_TAU",
    "feature_tau_c": "GR_FEAT_TAU_C",
    "topk.k": "GR_TOPK_K",
    "compression.rate": "GR_COMPRESSION_RATE",
    "compression.llmlingua_model": "GR_LLMLINGUA_MODEL",
    "greedy.min_gain": "GR_GREEDY_MIN_GAIN",
    "greedy.lambda": "GR_GREEDY_LAMBDA",
    "prompted_scores.keep_threshold": "GR_PROMPTED_KEEP_THRESHOLD",
    "prompted_scores.stop_threshold": "GR_PROMPTED_STOP_THRESHOLD",
    "heuristic_stop.gain_threshold": "GR_STOP_GAIN_THRESHOLD",
    "heuristic_stop.min_rounds": "GR_STOP_MIN_ROUNDS",
    "heuristic_stop.patience": "GR_STOP_PATIENCE",
    "heuristic_stop.retain": "GR_STOP_RETAIN",
    "random.seed": "GR_ORCH_SEED",
    "random.params": "GR_RANDOM_PARAMS",
    "typesafe.model": "GR_TYPESAFE_MODEL",
    "typesafe.keep_min": "GR_TYPESAFE_KEEP_MIN",
    "typesafe.boilerplate_max": "GR_TYPESAFE_BOILERPLATE_MAX",
    "typesafe.stop_min": "GR_TYPESAFE_STOP_MIN",
    "typesafe.min_rounds": "GR_TYPESAFE_MIN_ROUNDS",
    "typesafe.support_k": "GR_TYPESAFE_SUPPORT_K",
    "typesafe.batch": "GR_TYPESAFE_BATCH",
    "typesafe.snippet_chars": "GR_TYPESAFE_SNIPPET_CHARS",
}


def orchestration_env(section: dict | None) -> dict[str, str]:
    """Flatten an ``orchestration:`` mapping into GR_* variable values.

    ``None`` values are skipped (the fork default applies), mappings such as
    ``random.params`` become JSON, everything else is rendered with ``str``
    so YAML numbers keep their spelling. Unknown keys raise so a typo in a
    config fails the run instead of silently running the default policy.
    """
    out: dict[str, str] = {}
    if not section:
        return out
    if not isinstance(section, dict):
        raise ValueError(f"orchestration must be a mapping, got {type(section).__name__}")
    for key, value in _flatten(section):
        env_name = _ORCH_ENV_MAP.get(key)
        if env_name is None:
            known = ", ".join(sorted(_ORCH_ENV_MAP))
            raise ValueError(f"orchestration: unknown key {key!r}; known keys: {known}")
        if value is None:
            continue
        if isinstance(value, dict):
            out[env_name] = json.dumps(value, sort_keys=True)
        elif isinstance(value, bool):
            out[env_name] = "true" if value else "false"
        else:
            out[env_name] = str(value)
    return out


def _flatten(section: dict, prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key, value in section.items():
        dotted = f"{prefix}{key}"
        # random.params is itself a mapping (the sampled parameter vector); every
        # other nested mapping is a policy group to descend into.
        if isinstance(value, dict) and dotted not in _ORCH_ENV_MAP:
            items.extend(_flatten(value, f"{dotted}."))
        else:
            items.append((dotted, value))
    return items

# Used only if the fork's write_report does not yet accept answer_format.
# Official openai_client.py default template; older generate_report then
# appends "Context: {context}" after this custom_prompt.
_LEGACY_BROWSECOMP_PROMPT = QUERY_TEMPLATE_NO_GET_DOCUMENT


class GPTResearcherAgent:
    name = "gpt_researcher"

    def __init__(self, config: dict | None = None) -> None:
        self.config = config or {}
        self._imported = False
        # GR_* name -> effective value after YAML defaults and env overrides.
        self._orchestration_effective: dict[str, str] = {}

    # ── import / env ──────────────────────────────────────────────
    def _prepare_import(self) -> None:
        if self._imported:
            return
        # Resolution: config repo_path -> ADR_GR_DIR -> third_party/ -> sibling
        # clone. If none resolve, fall through to whatever `gpt_researcher` is
        # importable in the env; the trajectory_logger check in run() catches
        # a plain upstream install.
        loc = find_gpt_researcher(self.config.get("repo_path"))
        if loc.ok:
            repo_path = str(loc.path)
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
        for key, env_name in _ENV_MAP.items():
            if key in self.config and self.config[key] is not None:
                os.environ[env_name] = str(self.config[key])
        self._apply_orchestration()
        for k, v in (self.config.get("env") or {}).items():
            os.environ[str(k)] = str(v)
        # Snapshot after the raw env block so final_stats reports what the
        # fork will actually read.
        self._orchestration_effective = {
            env_name: os.environ[env_name]
            for env_name in sorted(_ORCH_ENV_MAP.values())
            if os.environ.get(env_name, "").strip()
        }
        if (
            os.environ.get("GR_STRICT_RESEARCH_BUDGET") == "1"
            and os.environ.get("GR_RESEARCH_BUDGET") == "10000"
            and self._orchestration_effective.get("GR_ORCHESTRATOR") == "prompted_scores"
            and (
                self._orchestration_effective.get("GR_PROMPTED_KEEP_THRESHOLD") != "6"
                or self._orchestration_effective.get("GR_PROMPTED_STOP_THRESHOLD") != "3"
            )
        ):
            raise ValueError("Strict 10K prompted_scores requires effective keep=6 and stop=3")
        traj_dir = self.config.get("trajectory_dir")
        if traj_dir:
            os.environ["TRAJECTORY_OUTPUT_DIR"] = str(Path(traj_dir).expanduser().resolve())
        self._imported = True

    def _apply_orchestration(self) -> None:
        """Export the ``orchestration:`` section as GR_* defaults. A variable
        already set (non-empty) in the environment wins and is logged."""
        wanted = orchestration_env(self.config.get("orchestration"))
        overridden: dict[str, tuple[str, str]] = {}
        for env_name, value in wanted.items():
            current = os.environ.get(env_name, "")
            if current.strip():
                if current != value:
                    overridden[env_name] = (value, current)
            else:
                os.environ[env_name] = value
        for env_name, (yaml_value, env_value) in sorted(overridden.items()):
            # Selecting the row from the shell is the supported workflow; a
            # knob overridden from the shell is more likely to be stale.
            level = logging.INFO if env_name == "GR_ORCHESTRATOR" else logging.WARNING
            _log.log(
                level,
                "orchestration: %s=%s from the environment overrides %s from the agent config",
                env_name, env_value, yaml_value,
            )

    def _answer_format(self, task: ResearchTask) -> str:
        explicit = str(self.config.get("answer_format") or "").strip()
        if explicit:
            return explicit
        cfg_env = str((self.config.get("env") or {}).get("GR_ANSWER_FORMAT") or "").strip()
        if cfg_env:
            return cfg_env
        if task.query.dataset == "browsecomp_plus":
            return str(os.environ.get("GR_ANSWER_FORMAT") or "browsecomp").strip()
        return ""

    async def _write_report(self, researcher: Any, task: ResearchTask) -> str:
        """Prefer the fork's browsecomp answer_format; fall back for older checkouts."""
        fmt = self._answer_format(task)
        if fmt:
            os.environ["GR_ANSWER_FORMAT"] = fmt
        else:
            os.environ.pop("GR_ANSWER_FORMAT", None)
        try:
            if fmt:
                return await researcher.write_report(answer_format=fmt)
            return await researcher.write_report()
        except TypeError:
            if fmt:
                try:
                    return await researcher.write_report(
                        custom_prompt=_LEGACY_BROWSECOMP_PROMPT.format(
                            Question=task.query.text
                        )
                    )
                except TypeError:
                    pass
            return await researcher.write_report()

    def _modules(self) -> tuple[Any, Any, Any]:
        self._prepare_import()
        gr = importlib.import_module("gpt_researcher")
        tok = importlib.import_module("gpt_researcher.utils.token_tracker").TokenTracker
        lat = importlib.import_module("gpt_researcher.utils.latency_tracker").LatencyTracker
        return gr.GPTResearcher, tok, lat

    @staticmethod
    def _search_intervals(LatencyTracker: Any) -> list[tuple[float, float]]:
        """``(start, end)`` of each search, on a fork that records them."""
        per_type = getattr(LatencyTracker, "per_type_latencies", {}) or {}
        return [tuple(iv) for iv in (per_type.get("search", {}) or {}).get("intervals", []) or []]

    @staticmethod
    def _call_log() -> Any:
        """The fork's per-call LLM log, or None on a fork without it."""
        try:
            return importlib.import_module("gpt_researcher.utils.llm_call_log").LLMCallLog
        except ImportError:
            return None

    @staticmethod
    def _research_budget_stats(deep: Any, TokenTracker: Any, gtraj: Any, wall: float | None) -> dict[str, Any]:
        """GR_RESEARCH_BUDGET record from the fork plus the research / writer
        split of tokens and wall time. Empty budget fields when the fork
        predates the research budget."""
        info = dict(getattr(deep, "research_budget_info", None) or {})
        per_tag = TokenTracker.get_per_usage_totals() if hasattr(TokenTracker, "get_per_usage_totals") else {}
        writer = per_tag.get("report_generation") or {}
        orch = per_tag.get("orchestrator") or {}
        synth = getattr(gtraj, "synthesis_cost", None)
        writer_s = float(getattr(synth, "latency_seconds", 0.0) or 0.0) if synth is not None else None
        info.update(
            writer_input_tokens=int(writer.get("input", 0) or 0),
            writer_output_tokens=int(writer.get("output", 0) or 0),
            orchestrator_input_tokens=int(orch.get("input", 0) or 0),
            orchestrator_output_tokens=int(orch.get("output", 0) or 0),
            writer_wall_s=writer_s,
            research_wall_s=(float(wall) - writer_s) if (wall is not None and writer_s is not None) else None,
        )
        budget = info.get("research_budget")
        spend = info.get("research_spend")
        if budget and spend is not None:
            info["spend_over_budget"] = float(spend) - float(budget)
        return info

    @staticmethod
    def _report_length_stats() -> dict[str, Any]:
        """GR_REPORT_WORDS outcome from the fork; empty when the fork predates it."""
        try:
            from gpt_researcher.actions import report_generation as rg
        except ImportError:
            return {}
        return dict(getattr(rg, "REPORT_LENGTH_LOG", None) or {})

    @staticmethod
    def _token_stop_stats(deep: Any, TokenTracker: Any, gtraj: Any) -> dict[str, Any]:
        """The fork's token stopping-rule record plus how the run actually ended.

        GR_STOP_TOTAL_TOKENS is a stopping rule, not a hard cap, so the final
        total is compared with the target here: ``ended_above_target`` and
        ``overshoot_tokens`` say whether and by how much it was exceeded."""
        info = dict(getattr(deep, "token_stop_info", None) or {})
        totals = TokenTracker.get_totals()
        final_tokens = int(totals.get("input_tokens", 0)) + int(totals.get("output_tokens", 0))
        synth = getattr(gtraj, "synthesis_cost", None)
        report_tokens = (
            int(getattr(synth, "tokens_input", 0) or 0) + int(getattr(synth, "tokens_output", 0) or 0)
            if synth is not None else None
        )
        target = info.get("stop_total_tokens")
        info.update(
            final_tokens=final_tokens,
            report_tokens=report_tokens,
            ended_above_target=bool(target) and final_tokens > int(target),
            overshoot_tokens=max(0, final_tokens - int(target)) if target else None,
        )
        return info

    # ── run ───────────────────────────────────────────────────────
    async def run(self, task: ResearchTask, ctx: AgentContext) -> Trajectory:
        GPTResearcher, TokenTracker, LatencyTracker = self._modules()

        # gpt-researcher's trackers are process-global; the harness runs queries
        # under a semaphore, so reset here and read back before returning.
        TokenTracker.reset()
        LatencyTracker.reset()
        CallLog = self._call_log()
        if CallLog is not None:
            CallLog.reset()

        # Query.text stays the raw question (judge [question] + ground_truth).
        # Official openai_client wraps QUERY_TEMPLATE_NO_GET_DOCUMENT as the
        # user message; wrapping here would poison BM25, so the fork applies
        # that template only in write_report.
        researcher = GPTResearcher(query=task.query.text, report_type="deep")
        t0 = time.perf_counter()
        await researcher.conduct_research()
        report_text = await self._write_report(researcher, task)
        wall = time.perf_counter() - t0

        deep = getattr(researcher, "deep_researcher", None)
        logger = getattr(deep, "trajectory_logger", None)
        if logger is None:
            raise RuntimeError(
                "gpt-researcher did not expose deep_researcher.trajectory_logger; "
                "is the instrumented fork on sys.path?"
            )
        gtraj = logger.trajectory

        state = self._build_state(task, gtraj, report_text)
        traj = state.trajectory()
        traj.final_stats.update(self._extra_stats(gtraj, wall))
        traj.final_stats["orchestration"] = dict(self._orchestration_effective)
        # Token stopping rule (GR_STOP_TOTAL_TOKENS): whether it stopped research,
        # and whether the run still ended above the target.
        traj.final_stats["token_stop"] = self._token_stop_stats(deep, TokenTracker, gtraj)
        # Research-only budget (GR_RESEARCH_BUDGET): spend before writing, whether
        # and when it ran out, ignored TERMINATEs, and the research/writer split
        # of tokens and wall time (research latency excludes the report).
        traj.final_stats["research_budget"] = self._research_budget_stats(deep, TokenTracker, gtraj, wall)
        strict = traj.final_stats["research_budget"].get("strict")
        traj.final_stats["no_source_fallback"] = bool(getattr(researcher, "no_source_fallback", False))
        if strict is not None:
            traj.final_stats["policy_not_reached"] = not strict["first_policy_checkpoint_reached"]
        # What reached the writer: words collected vs used and which cap cut
        # them (all cuts 0 means nothing was truncated), plus the report's
        # length target outcome (first-draft words, whether it was rewritten).
        traj.final_stats["writer_context"] = dict(getattr(deep, "writer_context_info", None) or {})
        traj.final_stats["report_length"] = self._report_length_stats()
        # One record per LLM call (start, end, tokens, tier, attempts, Flex
        # capacity waits); wall_s_excl_capacity_wait takes Flex queueing out
        # of latency (calls run one at a time at concurrency 1).
        if CallLog is not None:
            calls = CallLog.get_records()
            call_summary = CallLog.summary()
            call_summary["wall_s_excl_capacity_wait"] = round(
                max(0.0, wall - float(call_summary.get("capacity_wait_s", 0.0))), 4
            )
            traj.final_stats["llm_calls"] = calls
            traj.final_stats["llm_call_summary"] = call_summary
            traj.final_stats["latency_breakdown"] = latency_breakdown(
                wall, calls, self._search_intervals(LatencyTracker)
            )
        traj.final_stats["retrieved_docids"] = self._retrieved_docids(researcher, gtraj)
        # Which models actually ran and what each usage tag (e.g. the prompted
        # policy's "orchestrator" calls) cost, from the fork's TokenTracker.
        for key, attr in (("tokens_by_model", "per_model_totals"), ("tokens_by_tag", "per_usage_totals")):
            traj.final_stats[key] = {
                name: dict(row) for name, row in (getattr(TokenTracker, attr, None) or {}).items()
            }
        traj.final_stats["_label_items"] = [
            {
                "id": iid,
                "url": e.source_url,
                "text": e.content,
                "subquery": e.source_subquery,
                "tree_depth": e.tree_depth,
                "retrieval_round": e.retrieval_round,
            }
            for iid, e in gtraj.evidence.items()
        ]
        self._fill_meter(
            ctx,
            TokenTracker,
            LatencyTracker,
            n_fetches=len(getattr(researcher, "visited_urls", ()) or ()),
        )

        if self.config.get("keep_trajectory_files", True):
            self._copy_trajectory_files(ctx, gtraj.query_id, task.query.id)
        return traj

    # ── conversion ────────────────────────────────────────────────
    def _build_state(self, task: ResearchTask, gtraj: Any, report_text: str) -> ResearchState:
        state = ResearchState(task.query, task.budget)

        # Evidence id -> full EvidenceItem, used to look up content when
        # injecting items one round at a time.
        ev_lookup: dict[str, Any] = {}
        for iid, e in gtraj.evidence.items():
            ev_lookup[iid] = e

        # Each gpt-researcher round becomes one PRUNE step. Evidence and
        # frontier are injected *after* record_step so that stats_before
        # reflects the state prior to this round, not the end-of-run state.
        for snap in gtraj.rounds:
            rc = snap.round_cost
            kept = list(snap.decision.kept_item_ids) if snap.decision else []
            pruned = list(snap.decision.pruned_item_ids) if snap.decision else []
            kept_set = set(kept)
            new_urls = [ev_lookup[i].source_url for i in snap.new_item_ids if i in ev_lookup]
            kept_urls = [ev_lookup[i].source_url for i in kept if i in ev_lookup]
            pruned_urls = [ev_lookup[i].source_url for i in pruned if i in ev_lookup]

            # Record the step. compact_stats() runs here and captures the
            # evidence pool and frontier as they stood before this round.
            state.record_step(
                OrchestratorAction(
                    type=ActionType.PRUNE,
                    evidence_ids=pruned,
                    rationale=f"round {snap.round_id}: EmbeddingsFilter kept {len(kept)}, pruned {len(pruned)}",
                ),
                observation=(
                    f"new={len(snap.new_item_ids)} retained_after={len(snap.retained_ids)} "
                    f"search_calls={rc.search_calls} llm_calls={rc.llm_calls}"
                ),
                tokens=TokenUsage(
                    prompt_tokens=rc.tokens_input,
                    completion_tokens=rc.tokens_output,
                    total_tokens=rc.tokens_input + rc.tokens_output,
                ),
                latency_s=float(rc.latency_seconds),
                extra={
                    "round_id": snap.round_id,
                    "decision_type": snap.decision.type if snap.decision else None,
                    "kept_item_ids": kept,
                    "pruned_item_ids": pruned,
                    "new_item_ids": list(snap.new_item_ids),
                    "new_docids": docids_from_urls(new_urls),
                    "kept_docids": docids_from_urls(kept_urls),
                    "pruned_docids": docids_from_urls(pruned_urls),
                    "search_queries": [fn.subquery for fn in snap.frontier],
                    "n_retained_after": len(snap.retained_ids),
                    "search_calls": rc.search_calls,
                    "llm_calls": rc.llm_calls,
                    "frontier": [
                        {
                            "node_id": fn.node_id,
                            "status": fn.status,
                            "subquery": fn.subquery,
                            "parent_subquery": fn.parent_subquery,
                        }
                        for fn in snap.frontier
                    ],
                },
            )

            # Add this round's frontier nodes as subtasks.
            for fn in snap.frontier:
                if fn.node_id not in state.subtasks:
                    state.subtasks[fn.node_id] = Subtask(
                        id=fn.node_id,
                        goal=fn.subquery,
                        status="open",
                    )
                state.subtasks[fn.node_id].status = "done" if fn.status == "completed" else "active"

            # Add this round's new evidence. Items from earlier rounds are
            # already present; first insertion wins (preserves retrieval_round).
            for iid in snap.new_item_ids:
                if iid in state.evidence:
                    continue
                e = ev_lookup.get(iid)
                if e is None:
                    continue
                state.evidence[iid] = Evidence(
                    id=iid,
                    url=e.source_url,
                    title="",
                    snippet=e.content[:500],
                    text=e.content,
                    query=e.source_subquery,
                    subtask_id=None,
                    score=0.0,
                    retained=iid in kept_set,
                    added_step=int(e.retrieval_round),
                    source_backend="gpt_researcher",
                )

            # Apply this round's keep/prune decisions. A later round may
            # flip was_retained for an item first seen in an earlier round.
            for iid in kept:
                if iid in state.evidence:
                    state.evidence[iid].retained = True
            for iid in pruned:
                if iid in state.evidence:
                    state.evidence[iid].retained = False

        sc = gtraj.synthesis_cost
        state.record_step(
            OrchestratorAction(
                type=ActionType.WRITE,
                report_draft=report_text,
                rationale="gpt-researcher write_report",
            ),
            observation=f"synthesis over {len(gtraj.final_context)} chars of context",
            tokens=TokenUsage(
                prompt_tokens=sc.tokens_input,
                completion_tokens=sc.tokens_output,
                total_tokens=sc.tokens_input + sc.tokens_output,
            ),
            latency_s=float(sc.latency_seconds),
            extra={"llm_calls": sc.llm_calls},
        )
        state.record_step(
            OrchestratorAction(type=ActionType.TERMINATE, rationale="deep research complete"),
            observation="stop",
        )
        # Citations are the URLs the report actually contains, matching
        # adr.eval.importers; state.citation_urls() would be every retained URL.
        state.report = Report(
            article=report_text, citations=list(dict.fromkeys(_URL.findall(report_text)))
        )
        return state

    @staticmethod
    def _retrieved_docids(researcher: Any, gtraj: Any) -> list[str]:
        """Corpus docids the run retrieved, for BrowseComp-Plus Recall.

        Only ``bcp://<docid>`` URLs count, i.e. hits served by
        ``adr serve-retriever``; live-web runs yield []. Sources are unioned
        because each sees a different subset: the trajectory logger records
        every page that reached the embeddings filter (kept or pruned),
        ``research_sources`` is every retriever hit the deep-research rounds
        aggregated, and ``visited_urls`` covers anything scraped.
        """
        urls: list[Any] = [e.source_url for e in (getattr(gtraj, "evidence", None) or {}).values()]
        for src in getattr(researcher, "research_sources", None) or []:
            urls.append(src.get("url") if isinstance(src, dict) else src)
        urls.extend(getattr(researcher, "visited_urls", None) or ())
        return docids_from_urls(urls)

    @staticmethod
    def _extra_stats(gtraj: Any, wall: float) -> dict[str, Any]:
        return {
            "cost_source": "gpt_researcher.TokenTracker",
            "gpt_researcher_query_id": gtraj.query_id,
            "num_rounds": gtraj.num_rounds,
            "evidence_total": gtraj.evidence_total,
            "evidence_retained_final": gtraj.evidence_retained_final,
            "fraction_pruned": round(float(gtraj.fraction_pruned), 4),
            "peak_context_length": gtraj.peak_context_length,
            "total_cost_usd": round(float(gtraj.total_cost), 6),
            "synthesis_prompt_tokens": gtraj.synthesis_cost.tokens_input,
            "synthesis_completion_tokens": gtraj.synthesis_cost.tokens_output,
            "synthesis_latency_s": round(float(gtraj.synthesis_cost.latency_seconds), 4),
            "subquestions": list(gtraj.subquestions),
            "agent_wall_s": round(wall, 4),
        }

    @staticmethod
    def _fill_meter(
        ctx: AgentContext, TokenTracker: Any, LatencyTracker: Any, *, n_fetches: int = 0
    ) -> None:
        meter = (ctx.extra or {}).get("meter")
        if meter is None:
            return
        totals = TokenTracker.get_totals()
        meter.prompt_tokens = int(totals.get("input_tokens", 0))
        meter.completion_tokens = int(totals.get("output_tokens", 0))
        meter.total_tokens = meter.prompt_tokens + meter.completion_tokens
        per_type = LatencyTracker.per_type_latencies
        llm = per_type.get("llm", {})
        search = per_type.get("search", {})
        meter.n_calls = int(llm.get("count", 0))
        meter.llm_latency_s = float(llm.get("total_latency", 0.0))
        meter.n_search_calls = int(search.get("count", 0))
        # Searches for parallel sub-queries overlap, so their summed durations
        # can exceed wall time. Use the union of their intervals when the fork
        # records them; fall back to the sum on older forks.
        intervals = search.get("intervals") or []
        meter.search_latency_s = (
            union_seconds(intervals) if intervals else float(search.get("total_latency", 0.0))
        )
        # Scrapes are not in LatencyTracker; visited_urls is the set of pages fetched.
        meter.n_fetch_calls = int(n_fetches)

    def _copy_trajectory_files(
        self, ctx: AgentContext, gr_query_id: str, harness_query_id: str
    ) -> None:
        run_dir = (ctx.extra or {}).get("run_dir")
        src_dir = Path(os.environ.get("TRAJECTORY_OUTPUT_DIR", Path.cwd() / "trajectory_logs"))
        if not run_dir:
            return
        dest = Path(run_dir) / "gpt_researcher"
        dest.mkdir(parents=True, exist_ok=True)
        for suffix in (".json", "_emb.npz"):
            src = src_dir / f"trajectory_{gr_query_id}{suffix}"
            if src.exists():
                shutil.copy2(src, dest / f"{harness_query_id}{suffix}")


def build(config: dict | None = None) -> ResearchAgent:
    return GPTResearcherAgent(config)
