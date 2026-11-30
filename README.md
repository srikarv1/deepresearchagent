# deepResearchAgent harness

An evaluation harness for testing deep research agent architectures on **DeepResearch Bench** (RACE + FACT) and **DeepResearchGym** (quality, key-point recall, citation faithfulness).

The harness owns everything except the agent: query loading, budgeted execution, cost measurement, export in each benchmark's official format, invocation of the official judges, and run-to-run comparison. Agent implementations are deliberately left as stubs.

## Design commitments

Two things drive most of the structure here:

**Judges are never reimplemented.** The official rubrics carry hard scoring rules, e.g. in DeepResearchGym a report with no source URLs scores zero on Support, and any rubric deficiency caps the score at 8. Paraphrasing those prompts inflates scores and makes results incomparable to published numbers. So the harness writes each benchmark's expected file layout and invokes the upstream judge functions directly, then aggregates raw results into structured scores.

**Cost is measured, not self-reported.** Token and latency numbers would be worthless if they depended on an agent remembering to log them. `MeteredLLM` and `MeteredSearch` wrap the model and search clients before the agent ever sees them, so every call is counted whether or not the agent cooperates. Budgets are charged from the same place.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Point the harness at the official judge repos. Existing clones anywhere on disk are symlinked rather than re-cloned:

```bash
bash scripts/bootstrap_third_party.sh
adr doctor          # shows which repos and keys resolved
```

`adr doctor` is the fastest way to see why a judge is being skipped.

### Which key does what

| Key | Needed for |
|---|---|
| `OPENAI_API_KEY` | DeepResearch Bench RACE + FACT (judge `backend: openai` in `configs/eval/deep_research_bench.yaml`, the checked-in value), and all Gym judges. Honours `OPENAI_BASE_URL` for local vLLM/Ollama. |
| `OPENROUTER_API_KEY` | DeepResearch Bench RACE + FACT with judge `backend: openrouter`. |
| `JINA_API_KEY` | FACT only; it scrapes every cited page. |
| `DEEPRESEARCHGYM_API_KEY` | The Gym retrieval sandbox. |
| `TAVILY_API_KEY` | Live web search, typical for DeepResearch Bench runs. |

## Score a question and report pair

The quickest way to exercise the whole evaluation path. Matching a benchmark query id matters: RACE pairs your report to its reference article by exact prompt string, and key-point recall needs an id that has key points.

```bash
adr score --report myreport.md --query-id 923549
```

The question is filled in from the benchmark. To score an off-benchmark query, pass `--question` instead; you then get Gym quality but not key-point recall.

```bash
adr score --report myreport.md --question "Does creatine help with cognition?"
adr score --report data/fixtures/sample_report_51.md --query-id 51 --dataset deep_research_bench
adr score --reports-dir path/to/folder-of-q-and-a-files
adr score --drb-jsonl path/to/raw.jsonl
adr score --report myreport.md --query-id 923549 --local-only   # no judge calls
```

To check the wiring without a judge key, run `pytest tests/test_official_gym_wiring.py`. It drives the real upstream Gym scripts against a stub judge and asserts an exactly predictable aggregate.

## Run an agent

```bash
adr run --config configs/default.yaml --limit 2          # fixture agent, mock LLM, mock corpus
adr run --agent pilot --dataset deep_research_gym --limit 20 \
  --llm openai_compat --search gym --official deep_research_gym
```

Then compare a baseline against a candidate. Quality, cost, and structure are reported separately, because "fewer tokens" and "higher score" should never be averaged into one number:

```bash
adr compare runs/<baseline> runs/<candidate>
```

## Run gpt-researcher as the baseline

The instrumented [gpt-researcher fork](https://github.com/WilliamOdinson/gpt-researcher) is wired in as the `gpt_researcher` agent.

```bash
bash scripts/bootstrap_third_party.sh    # also links or clones the fork
pip install -e third_party/gpt-researcher
adr doctor
adr run --config configs/gpt_researcher_gym.yaml --limit 5
```

It brings its own LLM and retrieval stack, so cost comes from the fork's `TokenTracker` rather than `MeteredLLM`; `final_stats.cost_source` says so. Each deep-research round is one `prune` step and `write_report()` is the `write` step. The fork's raw `trajectory_<id>.json` and `_emb.npz` land in `<run_dir>/gpt_researcher/`. Keep `concurrency: 1`; the fork's trackers are process-global.

## Implement an agent

Fill in `src/adr/agents/deep_research.py` or `pilot.py`. The contract is one method:

```python
async def run(self, task: ResearchTask, ctx: AgentContext) -> Trajectory:
    # ctx.llm.complete(...)       metered automatically
    # ctx.search.search / fetch   metered automatically
    # return a Trajectory with report.article set
```

Register it in `src/adr/agents/registry.py`. `ResearchState` is optional but gives you an evidence pool with retain/prune/superseded, a subtask frontier, budget accounting, and `compact_stats()` for a small observation instead of raw passages.

Budgets are charged as you spend. With `budget.enforce: true` the overrunning call raises `BudgetExceeded`; with `false` the overrun is recorded in `n_budget_violations` and the trajectory finishes.

## Layout

```
src/adr/
  agents/         implement your agent here (deep_research.py, pilot.py are stubs)
                  gpt_researcher.py wraps the instrumented gpt-researcher fork
  core/
    state.py      evidence pool, frontier, budget, compact_stats()
    instrument.py MeteredLLM / MeteredSearch / CostMeter
  llm/            mock | openai_compat
  tools/          mock | gym (ClueWeb22 + FineWeb) | tavily
  datasets/       official query loaders
  eval/
    exporters.py  official file formats
    importers.py  arbitrary reports -> Trajectory
    repos.py      locating the judge checkouts
    scoring.py    upstream aggregation formulas + result parsers
    deep_research_bench.py / deep_research_gym.py
    compare.py    quality vs cost vs structure
  runner/         experiment driver
configs/          default + per-agent + per-bench
data/benchmarks/  official query files, byte-identical to upstream
third_party/      judge checkouts (gitignored)
```

## Metrics

Local metrics need no judge and are always computed:

| Metric | Meaning |
|---|---|
| `mean_tokens`, `mean_prompt_tokens`, `mean_completion_tokens` | measured at the client, not self-reported |
| `mean_wall_s` | real end-to-end wall clock per query |
| `mean_n_llm_calls`, `mean_n_searches`, `mean_n_reads` | measured call counts |
| `mean_n_retained`, `mean_n_pruned`, `mean_prune_rate` | evidence pool churn |
| `n_budget_violations` | queries that overran their budget |

Judge metrics land in `summary.json` under `scores` (flattened, comparable) and `official` (full detail including subprocess logs):

| Metric | Source |
|---|---|
| `race_overall_score` and its four dimensions | `race_result.txt` |
| `fact_valid_rate`, `fact_total_citations` | `fact_result.txt` |
| `gym_quality` plus per-criterion ratings | `quality_<judge>.json` |
| `gym_average_support_rate` / `omitted` / `contradicted` | `relevance_<judge>.json` |
| `gym_citation_score` | `faithfullness_<judge>.json` |

## Report formats the judges expect

**DeepResearch Bench** — `data/test_data/raw_data/<model>.jsonl`, one row per query. The prompt must match the benchmark's query file exactly or RACE cannot find the reference article.

```json
{"id": 51, "prompt": "...", "article": "...markdown with citations..."}
```

**DeepResearchGym** — one folder per system containing `<id>.q` (query) and `<id>.a` (report).

## Tests

```bash
pytest
```

The suite runs offline. `tests/test_official_gym_wiring.py` drives the real upstream Gym scripts against the mock judge and asserts an exactly predictable aggregate, so it fails if the invocation contract or the scoring math drifts. `tests/test_official_drb_wiring.py` does the same for RACE with a stub, without touching your checkout. Tests that need a judge repo skip themselves when it is absent.

## Complete the clean research-budget study

```bash
bash scripts/finish_study.sh                              # offline plan/reporting only
bash scripts/finish_study.sh --preflight                  # read-only readiness checks
bash scripts/finish_study.sh --execute                    # fill missing cells, 10 queries/benchmark
bash scripts/finish_study.sh --execute --drg-count 50 --drb-count 47
```

Run again with the same arguments to resume. Compatible completed reports and
judge metrics are reused. `--source` selects an existing checkout to read;
`--output` selects a separate results directory. `STUDY_PYTHON` overrides the
project interpreter. Generation settings and question IDs are frozen; counts
can increase, but incompatible source/settings require another cohort.

The main comparison pairs the same queries across no pruning, extractive,
direct prompted, scored prompted, BC and DPO at 100K, 150K and 200K.
Each query gets one shared research allowance across branches. One paid
gpt-6.1-sol input token uses one unit and one output token uses five. This
fixed weight is a study convention. Paid prompting counts toward the
allowance. Local BC/DPO inference and report writing are excluded. Generation
cost estimates include writing and assume $1/M input and $5/M output.

In the main comparison, research continues past policy stop requests. A
separate 200K comparison honors them. In-flight work can overshoot, so report
realized spend alongside the allowance. The tree has depth 3 and breadth 4
and may reach level 3. The main evidence target is 50K. The 100K-evidence
follow-up is reported separately. The writer has a 250K-token input guard
and targets 3,000 words within 10%. Research and writing times are measured
separately.

Calibrate the scored prompt on separate dev queries. Compare BC and DPO
against **both** prompted baselines using paired differences on shared
queries with three completed judge passes per report. Confidence intervals
resample queries. The reported SD measures variation across repeated judge
scores of the same report. The initial cohort has 10 queries per benchmark
by design. The expansion supports 50 Gym and 47 English Bench evaluation
queries after reserving three Bench questions for calibration.

Preflight checks both GPU adapters, credentials, Tavily balance, the patched
DRB judge and any existing DRB watcher before paid execution.

### Budget-aware learned policies

Run `python scripts/prepare_preferences.py INPUT.jsonl NEW_DIR` with judged
alternatives from the same checkpoint. Each prompt must record its actual
budget, spend and remaining allowance. The exporter checks writer allowances,
judge pass counts and the DRG rubric across candidates. It uses mean Overall,
drops tied winners and rejects pairs where the winning action has lower Support.
Each eligible checkpoint contributes one BC example and one DPO pair.
Use `--split-file` to supply train, val and test query IDs. Reserved pilot
queries remain excluded from training and validation.

Upload the four generated files under the training notebook’s
`data/$PILOT_CORPUS` directory. Set the same corpus name for training and
serving. Supply matching `BC_ADAPTER_MODEL` and `DPO_ADAPTER_MODEL` names to
the server and runner. For evaluation, select `ROOT`, `QUERIES`, `BUDGETS`,
`ARMS` and `STOPPERS` explicitly and use a fresh results root for new adapters.
Set `GR_LEARNED_BUDGET_IN_STATE=1` for policies trained with budget text.

For offline evidence-retention training, run
`python scripts/efficient_teacher.py --rollouts ROLLOUT_DIR --output NEW_CORPUS`.
The default `coverage` target keeps supporting pages while they fit the context
budget in the prompt. Each extra page for a key point counts less than the last.
DPO prefers the selection with more support among alternatives from the same
state that fit the same budget. It never prefers one for using fewer tokens.
`--objective minimum --redundancy N` (needs the `teacher` extra) rebuilds the
fewest-token target for ablations. Training rollouts link fewer corroborating
pages to lower key-point recall, so it isn't recommended for new adapters.
Neither target changes ALLOC or DECISION, so neither teaches when to stop.
Cached support labels are used only to build training and development targets.
The four files use the training notebook's corpus layout.

For judged alternative rollouts, pass `--quality-and-tokens` to
`prepare_preferences.py`. Supply measured `paid_research_input_tokens` and
`paid_research_output_tokens` per completed candidate under the same accounting
boundary. This mode requires higher Overall, at least equal Support, and fewer
total paid research tokens. The budget's weighted spend and report-generation
cost are separate measures. Use stop-respected evaluation to measure voluntary
research savings and paired held-out reports to evaluate quality.

Use `PILOT_CORPUS` to select the generated corpus in the notebook. These retention-only checkpoints use the original state format. Leave `GR_LEARNED_BUDGET_IN_STATE` disabled for these adapters.
