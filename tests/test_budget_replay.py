import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("budget_replay", Path(__file__).parents[1] / "scripts" / "budget_replay.py")
br = importlib.util.module_from_spec(spec)
sys.modules["budget_replay"] = br  # dataclasses look their module up here
spec.loader.exec_module(br)


def call(tag, tokens):
    return {"usage_tag": tag, "input_tokens": tokens, "output_tokens": 0}


def test_units_splits_the_call_log_into_steps_and_rounds():
    calls = [call("deep_research_plan", 100), call("deep_search_query_gen", 5)]
    calls += [c for _ in range(4) for c in (call("subquery_generation", 10), call("deep_process_results", 20))]
    calls += [call("deep_search_query_gen", 5), call("subquery_generation", 10), call("deep_process_results", 20)]
    calls += [call("report_generation", 300)]
    plan, steps, report, per_round = br.units({"llm_calls": calls})
    assert (plan, report, per_round) == (100, 300, [4, 1])
    assert steps == [35, 30, 30, 30, 35]  # each round's query-gen call goes to its first step


def item(iid, sq):
    return br.Item(iid, f"https://x/{iid}", "text", 1, 1, None, sq)


def test_search_queries_are_split_evenly_over_a_rounds_steps_in_order():
    items = {f"i{k}": item(f"i{k}", f"q{k // 2}") for k in range(8)}  # 4 search queries, 2 items each
    raw = {"rounds": [{"new_item_ids": [f"i{k}" for k in range(8)]}]}
    assert br.subquery_order(raw, items, [2]) == [{"q0", "q1"}, {"q2", "q3"}]


def test_learnings_are_the_lines_before_the_first_item():
    ctx = "fact one [Source: https://a]\nfact two\nSource: https://a\nContent: page\n"
    assert br.split_learnings(ctx) == ["fact one [Source: https://a]", "fact two"]


# ── --rule fill: stop, run past, fill ────────────────────────────────────


def test_writer_limits_use_the_runs_own_writer_record():
    # clean run that had to cap its writer context
    assert br.writer_limits({"writer_context": {"word_cap": 130000, "writer_max_input_tokens": 250000},
                             "orchestration": {"GR_FINAL_ITEM_MAX_WORDS": "0"}}, 25000, 1500) == (130000, 0)
    # clean run whose writer context needed no cap
    assert br.writer_limits({"writer_context": {"word_cap": None, "writer_max_input_tokens": 250000},
                             "orchestration": {"GR_FINAL_ITEM_MAX_WORDS": "0"}}, 25000, 1500) == (br.UNCAPPED_WORDS, 0)
    # older run without the record: the fork's defaults
    assert br.writer_limits({"orchestration": {"GR_FINAL_ITEM_MAX_WORDS": "1500"}}, 25000, 1500) == (25000, 1500)
    assert br.writer_limits({}, 25000, 1500) == (25000, 1500)


def test_choose_steps_stops_where_the_live_rule_stops_then_runs_past():
    # research so far after each step, and the method's own writer context then
    research = [20, 40, 60, 80]
    kept = [10, 30, 50, 70]
    # live rule: step 1 (20+0+10+5=35 <= 60) and step 2 (40+30+5=75 > 60) -> stop after 1
    # run past: step 2 leaves 60-40-5 = 15 >= kept before (10) -> take it
    pick = br.choose_steps(research, kept, budget=60, fixed=0, report=5)
    assert pick == {"n": 2, "ran_past": True, "room": 15}


def test_choose_steps_does_not_run_past_when_it_would_starve_the_writer():
    # DPO-like: small context; the next step leaves less room than the writer had
    research = [50, 67, 88]
    kept = [20, 25, 12]
    pick = br.choose_steps(research, kept, budget=100, fixed=0, report=8)
    # live rule: step 1 (78) ok, step 2 (100) ok, step 3 (108) no -> 2;
    # run past to 3 would leave 4 < 25 -> stay at 2, with 25 of room to fill
    assert pick == {"n": 2, "ran_past": False, "room": 25}


def test_choose_steps_does_not_run_past_when_research_alone_overflows():
    research = [50, 100, 160]
    kept = [5, 5, 5]
    pick = br.choose_steps(research, kept, budget=150, fixed=0, report=10)
    assert pick == {"n": 2, "ran_past": False, "room": 40}


def test_choose_steps_always_takes_the_first_step():
    pick = br.choose_steps([80, 120], [100, 100], budget=100, fixed=0, report=10)
    assert pick["n"] == 1 and pick["room"] == 10


def test_dropped_items_are_ranked_by_relevance_to_the_question():
    items = {
        "a": br.Item("a", "u", "t", 1, 1, None, "q1"),
        "b": br.Item("b", "u", "t", 1, 1, None, "q1"),
        "c": br.Item("c", "u", "t", 1, 1, None, "q1"),
        "d": br.Item("d", "u", "t", 1, 1, None, "q2"),  # from a step not run yet
    }
    run = {"items": items, "raw": {"evidence": {k: {} for k in "abcd"}},
           "rank_query_emb": [1.0, 0.0],
           "all_vec": {"a": [0.0, 1.0], "b": [1.0, 0.0], "c": [0.7, 0.7], "d": [1.0, 0.0]}}
    kept = [items["c"]]
    out = br.dropped_items(run, 1, kept, [{"q1"}, {"q2"}])
    assert [it.item_id for it in out] == ["b", "a"]  # c is kept; d was never found


def test_choose_steps_runs_past_when_there_is_nothing_to_fill_with():
    # no pruning: run past shrinks the context (room 15 < 30 before), but staying
    # would leave 25 of room with no dropped evidence -> run past and trim
    research = [20, 40, 60]
    kept = [30, 60, 90]
    assert br.choose_steps(research, kept, budget=90, fixed=0, report=10, available=[30, 60, 90]) == \
        {"n": 2, "ran_past": True, "room": 40}
    # same, but enough dropped evidence to fill the room at the stop -> stay and fill
    research, kept = [20, 70], [30, 40]
    pick = br.choose_steps(research, kept, budget=90, fixed=0, report=10, available=[80, 90])
    assert pick == {"n": 1, "ran_past": False, "room": 60}


def test_orchestrator_calls_belong_to_the_step_they_decided_on():
    calls = [call("deep_research_plan", 100), call("deep_search_query_gen", 5),
             call("subquery_generation", 10), call("deep_process_results", 20),
             call("orchestrator", 7),  # checkpoint after step 1
             call("deep_search_query_gen", 5), call("subquery_generation", 10), call("deep_process_results", 20),
             call("report_generation", 300)]
    plan, steps, report, per_round = br.units({"llm_calls": calls})
    assert steps == [42, 35] and plan == 100 and report == 300


def test_prefix_tags_add_up_to_the_steps_units_counts():
    calls = [call("deep_research_plan", 100), call("deep_search_query_gen", 5),
             call("subquery_generation", 10), call("deep_process_results", 20), call("orchestrator", 7),
             call("deep_search_query_gen", 5), call("subquery_generation", 10), call("deep_process_results", 20),
             call("orchestrator", 3), call("subquery_generation", 9),  # a later, cancelled step
             call("report_generation", 300)]
    stats = {"llm_calls": calls}
    plan, steps, _, _ = br.units(stats)
    for n in range(1, len(steps) + 1):
        tags = br.prefix_tags(stats, n)
        assert sum(v["input"] + v["output"] for v in tags.values()) == plan + sum(steps[:n])
        assert "report_generation" not in tags
    assert br.prefix_tags(stats, 1)["orchestrator"]["input"] == 7
