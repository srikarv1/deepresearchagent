# Strict 10K DRB and DRG experiment

The primary grid has 120 reports: two benchmarks, six arms per benchmark,
and ten existing evaluation queries per arm. Each report has one seed
and a 10,000-unit research budget (input + 5 × output). Writer usage and
local BC/DPO orchestration are excluded. Prompted Sol orchestration counts.
Force-full preserves historical continuation behavior. The controller can
still deny a request that cannot fit.

Use an isolated Python 3.13 environment with ADR and the pinned experimental
GPT Researcher checkout installed. Keep credentials in a private, ignored
`.env` file. The companion GPT Researcher branch is
`codex/extreme-budget` on the WilliamOdinson fork. The handoff pin is
`a3284e9a3f4dc8f944926e76ac107048066ac7e1`. Record the actual commit with each run.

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
