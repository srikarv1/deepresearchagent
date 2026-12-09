# Strict 10K DRB and DRG experiment

The primary grid has 120 reports: two benchmarks, six arms per benchmark,
and ten existing evaluation queries per arm. Each report has one seed
and a 10,000-unit research budget (input + 5 × output). Writer usage and
local BC/DPO orchestration are excluded. Prompted Sol orchestration counts.
Force-full preserves historical continuation behavior. The controller can
still deny a request that cannot fit.

Arms: `none`, `extractive`, `prompted`, `prompted_scores`, `bc`, `dpo`.
Both benchmarks use Sol for research and writing, depth 3, breadth 4,
concurrency 1, and a 50K retained-context setting. The writer targets
3,000 words, has a 250K input limit, and has rewrites disabled.

Use an isolated Python 3.13 environment with ADR and the pinned experimental
GPT Researcher checkout installed. Keep credentials in a private, ignored
`.env` file. The companion GPT Researcher branch is
`codex/extreme-budget` on the WilliamOdinson fork. The handoff pin is
`a3284e9a3f4dc8f944926e76ac107048066ac7e1`. Record the actual commit with each run.

## Teammate setup

Run these commands in Bash. Set `bench=drb` for the DRB checkout or
`bench=drg` for DRG. Use a separate checkout and environment for each.

```bash
bench=drg
git clone --branch "codex/extreme-$bench" \
  https://github.com/srikarv1/deepresearchagent.git "deepresearchagent-extreme-$bench"
cd "deepresearchagent-extreme-$bench"
git clone --branch codex/extreme-budget \
  https://github.com/WilliamOdinson/gpt-researcher.git third_party/gpt-researcher
git -C third_party/gpt-researcher switch --detach a3284e9a3f4dc8f944926e76ac107048066ac7e1
python3.13 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]' -e third_party/gpt-researcher
```

Supply `AZURE_OPENAI_API_KEY` and `SOL_BASE_URL` in the private `.env`.
DRG also requires `DEEPRESEARCHGYM_API_KEY`. DRB requires `TAVILY_KEYS_CSV`
pointing to a readable private key file or `TAVILY_API_KEY`. Set `chmod 600 .env`.
Use the study's dependency versions when reproducing results. The pilot
environment used Python 3.13.5, `openai==3.60.0`,
`langchain-openai==1.8.5`, and `tiktoken==0.14.0`.

## Offline and live validation

The focused offline suite passed **43 tests with zero attempted network
calls** in the validation run with sockets and DNS blocked. To select the
same tests:

```bash
(cd third_party/gpt-researcher &&
  PYTHONDONTWRITEBYTECODE=1 ../../.venv/bin/python -m pytest -p no:cacheprovider -q \
    tests/test_strict_research_budget.py tests/test_strict_research_lifecycle.py \
    tests/test_llm_flex_retries.py tests/skills/test_deep_research_research_budget.py \
    tests/test_orchestration_learned.py)
```

The updated no-pruning DRG pilot (170566) spent **9,249/10,000** weighted
research units with zero overshoot and zero uncertain spend. It reached
one policy checkpoint, retained all 20 evidence items, and generated a
2,892-word report body.

The updated DRB pilot (61) spent **8,589/10,000**, also with zero overshoot
and zero uncertain spend. Planning returned on its first 600-token
attempt and root generation produced four queries. Agent selection then
returned empty at its 263-token allowance. No branch completed, the
policy checkpoint was not reached, and the run saved a no-source
fallback without calling the writer. Agent selection is the remaining
observed bottleneck for DRB in this diagnostic.

## Validation pilots

From the corresponding experimental worktree:

```sh
BENCH=drg bash scripts/extreme_budget_run.sh pilot  # query 170566
BENCH=drb bash scripts/extreme_budget_run.sh pilot  # query 61
```

Each command schedules one no-pruning report under
`runs/extreme_<bench>_pilot_10k_v2`. Use `DRYRUN=1` for a non-writing
check. The live pilot requires approval. No judge, tuning run, or adapter
workload is scheduled by these commands.

## Primary grid

`BENCH=<bench> WRITER_MAX_INPUT_TOKENS=250000 bash scripts/extreme_budget_run.sh`
targets `runs/extreme_<bench>_v1`. The `prompted_scores` arm requires
the benchmark's authentic archived `thresholds.env`, containing exactly
`GR_PROMPTED_KEEP_THRESHOLD` and `GR_PROMPTED_STOP_THRESHOLD`.
The policy defaults (6 and 3) are not evidence of historical tuned values.
Do not start the full grid until the pair is recovered for each benchmark
or a replacement protocol is approved. BC/DPO require the existing
`pilot-bc-teacher` and `pilot-dpo-teacher` serving endpoint.

Record valid no-source fallbacks and whether a policy checkpoint was reached.
Invalid strict runs stay on disk and are excluded from aggregate comparisons.
In attempt telemetry, `outcome` describes the response while `usage_status`
describes accounting. Confirmed empty responses contribute to estimated cost.

The 10K diagnostics showed high reservation-to-input ratios and expensive
planning retries. Strict planning now deterministically fits evidence to
target 600 completion tokens on the first attempt. After an empty response,
one additional attempt is eligible only if removing more evidence permits
a higher completion allowance within the remaining budget. Planning can
continue with the original query if no usable follow-up plan is produced.
The byte-based reservation rule, reasoning settings and completion floors
continue to apply identically across both benchmarks and all arms.
