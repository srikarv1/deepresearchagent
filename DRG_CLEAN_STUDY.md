# DRG Clean Study — BC and DPO

## Experiment setup
- Base repository commit: 1852a04
- Methods: BC and DPO
- Weighted research budgets: 100K, 150K, 200K
- 10 queries per condition, 60 reports total
- Three GPT-5-mini judge passes per report
- 180 completed judge evaluations
- Report length target: 3000 words

## Evaluator setup

The DRG evaluator uses upstream commit:
d4d2433309d9da9be637c365618e7e01f8f9205a

To reconstruct the isolated recovery evaluator from the repository root:

    git clone https://github.com/cxcscmu/deepresearch_benchmarking.git third_party/deepresearchgym_recovery
    git -C third_party/deepresearchgym_recovery checkout d4d2433309d9da9be637c365618e7e01f8f9205a
    git -C third_party/deepresearchgym_recovery apply "$PWD/patches/deepresearchgym-recovery.patch"

The patch preserves evaluator compatibility fixes, API retry handling,
and diagnostic logging.

## Evaluation recovery

The initial evaluation completed 162 of 180 judge passes.
The remaining 18 were recovered without regenerating reports.

    DRG_RECOVERY=1 PYTHONUNBUFFERED=1 JUDGE_JOBS=2 JUDGE_TIMEOUT_S=1800 BENCH=drg ROOT=runs/clean_drg caffeinate -i bash scripts/clean_run.sh judge

Recovery reuses available Quality and KPR results within each judge
pass. Cache validation checks result counts rather than report identity.
The underlying cause of the original citation evaluation stalls was
not conclusively established.

## Results aggregation

    BENCH=drg ROOT=runs/clean_drg bash scripts/clean_run.sh table

Outputs:
- RESULTS.md
- results.tex
- results.json
- per_query.csv

Raw reports, judge outputs, trajectories and the exact recovery
evaluator are preserved in a separate local experiment backup.

Estimated API costs exclude judging, search, embeddings and local
model computation. Equal budget allowances do not imply identical
realized token expenditure.
