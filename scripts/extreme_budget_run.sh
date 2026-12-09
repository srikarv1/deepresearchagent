#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH=${BENCH:-drg}
case "$BENCH" in drg|drb) ;; *) exit 2 ;; esac
export ROOT="runs/extreme_${BENCH}_v1"
export BUDGETS=${BUDGETS:-"5000 10000 25000"}
for budget in $BUDGETS; do
  case "$budget" in 5000|10000|25000) ;; *) exit 2 ;; esac
done
export EXTREME_PRIMARY=1
if [ "${1:-extreme}" = pilot ]; then
  export BENCH=drg BUDGETS=10000 ARMS=none QUERIES=170566 JOBS=1
  export ROOT=runs/extreme_drg_pilot_10k_v1 WRITER_MAX_INPUT_TOKENS=250000
  [ ! -e "$ROOT" ] || { echo "Pilot directory already exists" >&2; exit 2; }
  exec bash scripts/clean_run.sh extreme
fi
case "${1:-extreme}" in
  extreme|judge|table) exec bash scripts/clean_run.sh "${1:-extreme}" ;;
  *) exit 2 ;;
esac
