#!/usr/bin/env bash
# Total-budget results for the clean study (scripts/clean_run.sh) from its
# existing research: every run of equal_200k is replayed so that research +
# writer input + report end at each total budget (scripts/budget_replay.py
# --rule fill). No research or search is rerun: one writer call per query,
# method and budget, with the clean study's writer (3,000-word report, no
# rewrite) on Sol / Azure Flex.
#
#   bash scripts/clean_budget_replay.sh check            # free: rebuild every run's writer context
#   bash scripts/clean_budget_replay.sh plan             # free: where each run is cut, per budget
#   bash scripts/clean_budget_replay.sh write            # paid: the writer calls
#   bash scripts/clean_budget_replay.sh judge            # paid: 3 judge passes of every new report
#   bash scripts/clean_budget_replay.sh table            # the clean study's table (mean ± SD over judge passes)
#   BENCH=drb bash scripts/clean_budget_replay.sh write
#
# Settings (environment):
#   BENCH          drg (default) | drb
#   ARMS           default "none extractive prompted prompted_scores bc dpo"
#   BUDGETS        default "100000 150000" (must be below the source runs' spend)
#   SOURCE         default runs/clean_<bench>/equal_200k
#   OUT            output root, default runs/clean_<bench>_total -> <OUT>/equal_100k/<arm>/..., the
#                  clean study's layout, so scripts/clean_results.py builds the same table from it
#   REPORT_TOKENS  tokens reserved for the report, default 7500 (3,000-word reports)
#   QUERIES        comma-separated query ids (default: every run in SOURCE)
# Credentials as in scripts/sol_budget.sh (Sol) and scripts/sol_budget_judge.sh (judge).
set -euo pipefail
cd "$(dirname "$0")/.."

stage=${1:?stage: check | plan | write | judge | table}
BENCH=${BENCH:-drg}
case $BENCH in
  drg) agent=configs/agents/gpt_researcher_gym_gptsol.yaml ;;
  drb) agent=configs/agents/gpt_researcher_bench_sol_d3.yaml ;;
  *) echo "BENCH must be drg or drb, got '$BENCH'" >&2; exit 1 ;;
esac
ARMS=${ARMS:-"none extractive prompted prompted_scores bc dpo"}
BUDGETS=${BUDGETS:-"100000 150000"}
SOURCE=${SOURCE:-runs/clean_$BENCH/equal_200k}
OUT=${OUT:-runs/clean_${BENCH}_total}
REPORT_TOKENS=${REPORT_TOKENS:-7500}
py=.venv/bin/python; [ -x "$py" ] || py=.venv/Scripts/python   # Windows venv
q=(); [ -n "${QUERIES:-}" ] && q=(--queries "$QUERIES")
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

for arm in $ARMS; do
  [ -d "$SOURCE/$arm" ] || { echo "no source runs at $SOURCE/$arm" >&2; exit 1; }
done

case $stage in
  check)
    for arm in $ARMS; do echo "== $arm"; "$py" scripts/budget_replay.py check "$SOURCE/$arm" ${q[@]+"${q[@]}"}; done ;;
  plan)
    for arm in $ARMS; do echo "== $arm"
      "$py" scripts/budget_replay.py plan "$SOURCE/$arm" --budgets $BUDGETS --rule fill \
        --report-tokens "$REPORT_TOKENS" ${q[@]+"${q[@]}"}; done ;;
  write)
    if [ -f .env ]; then set -a; source .env; set +a; fi
    if [ -n "${SOL_API_KEY:-}" ]; then
      export OPENAI_API_KEY=$SOL_API_KEY OPENAI_BASE_URL=${SOL_BASE_URL:?SOL_BASE_URL is required with SOL_API_KEY}
    elif [ -n "${AZURE_OPENAI_API_KEY:-}" ]; then
      export OPENAI_API_KEY=$AZURE_OPENAI_API_KEY
      export OPENAI_BASE_URL=${SOL_BASE_URL:-https://202610-deepres.openai.azure.com/openai/v1/}
    fi
    : "${OPENAI_API_KEY:?no Sol key: set SOL_API_KEY, AZURE_OPENAI_API_KEY or OPENAI_API_KEY}"
    unset GR_AZURE_SERVICE_TIER LLM_KWARGS   # Sol stays on Azure Flex
    # The writer's models from the clean study's agent config, then its report settings.
    eval "$("$py" scripts/budget_replay.py env "$agent")"
    export GR_REPORT_WORDS=3000 GR_REPORT_REWRITE=0
    for arm in $ARMS; do echo "== $arm"
      "$py" scripts/budget_replay.py check "$SOURCE/$arm" ${q[@]+"${q[@]}"} | tail -1
      "$py" scripts/budget_replay.py write "$SOURCE/$arm" --budgets $BUDGETS --rule fill \
        --report-tokens "$REPORT_TOKENS" --out "$OUT/equal_{k}k" ${q[@]+"${q[@]}"}
    done ;;
  judge)
    for b in $BUDGETS; do for pass in 1 2 3; do
      echo "== budget $b, judge pass $pass"
      JUDGE_PASS=$pass RUN_ROOT="$OUT/equal_$((b / 1000))k" bash scripts/sol_budget_judge.sh "$BENCH" $ARMS
    done; done ;;
  table)
    "$py" scripts/clean_results.py table "$OUT" --bench "$BENCH" ;;
  *) echo "stage must be check, plan, write, judge or table" >&2; exit 1 ;;
esac
