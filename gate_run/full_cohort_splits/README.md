# Full-cohort target splits (563 targets)

> **Superseded 2026-12-03 by `../full_cohort_splits_seq30/`.** The homology groups here compare RCSB 30% cluster ids fetched on different dates, which the RCSB renumbers between updates, so val/test are NOT homolog-free across batches (39 of the 76 stratified_fold2 test targets have a homolog in train). Kept unchanged because completed runs used these manifests.

Made by `make_full_cohort_splits.py` (repo root). 10 manifests: `{stratified,random}_fold{0..4}.json`,
plus `target_assignments.csv` (one row per target) and `split_summary.csv` (per-split counts).

## Cohort

563 targets = 146 original + 204 batch 1 + 131 batch 2 + 82 batch 3.
Graphs: the original 146 in `ppi_processed_graphs`, the 417 expansion targets in
`ppi_expansion_graphs`. Each manifest's `paths` resolve per target, so both directories are
covered; override with `--original-dir` / `--expansion-dir`.

## Homolog policy

**Every target that shares a 30% chain cluster with any other cohort target is pinned to train in
every fold.** Homology groups are connected components over shared clusters, so a chain family
never spans two splits. 179 targets are pinned; the 384 singletons are eligible for val/test.

This is stricter than `make_expanded_target_splits.py` (350 targets), which pinned only the 57
batch targets flagged `training_only` and left their original-146 homologs testable. The cost is
that 70 of the original 146 are no longer testable, so Chapter 3 comparisons on the original set
now cover 76 targets rather than 146.

| source | eligible for val/test | pinned to train |
|---|---|---|
| original_146 | 76 | 70 |
| batch1 | 134 | 70 |
| batch2 | 92 | 39 |
| batch3 | 82 | 0 |

All 82 batch-3 targets are eligible by construction: batch 3 required no chain family shared with
the earlier 481.

## Difficulty stratification

Difficulty = mean Spearman rho of raw ZRank2, PyDock and Rosetta scores against DockQ on each
target's sampled set (the Fig. 4 quantity; more negative = easier). Quintile bins over all 563.
The `stratified` scheme balances per-bin and total counts across folds; `random` ignores
difficulty and is the control. Both are 5-fold partitions in which every eligible target is in
test exactly once. Validation is ~10% of the cohort, drawn from the non-test eligible targets.

Typical fold: train 425, val 61, test 77.
