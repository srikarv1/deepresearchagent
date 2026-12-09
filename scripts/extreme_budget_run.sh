#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH=${BENCH:-drg}
case "$BENCH" in drg|drb) ;; *) exit 2 ;; esac
export ROOT="runs/extreme_${BENCH}_v1"
if [ "${BUDGETS:-10000}" != 10000 ]; then
  echo "The finalized experiment uses only 10000 weighted research tokens." >&2
  exit 2
fi
export BUDGETS=10000
export EXTREME_PRIMARY=1
if [ "${1:-extreme}" = pilot ]; then
  export ARMS=none JOBS=1 WRITER_MAX_INPUT_TOKENS=250000
  case "$BENCH" in drg) export QUERIES=170566 ;; drb) export QUERIES=61 ;; esac
  export ROOT="runs/extreme_${BENCH}_pilot_10k_v2"
  [ ! -e "$ROOT" ] || { echo "Pilot directory already exists" >&2; exit 2; }
  exec bash scripts/clean_run.sh extreme
fi
case "${1:-extreme}" in
  extreme|judge|table) exec bash scripts/clean_run.sh "${1:-extreme}" ;;
  *) exit 2 ;;
esac
