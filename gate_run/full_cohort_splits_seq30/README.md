# Full-cohort target splits, sequence homology (563 targets, homolog-free val/test)

Made 2026-12-03 by `make_full_cohort_splits.py --val-fraction 0.07` (repo root). Same format, cohort,
difficulty bins and partition code as `../full_cohort_splits/`; only the homology groups differ.
10 manifests `{stratified,random}_fold{0..4}.json`, plus `target_assignments.csv` and `split_summary.csv`.

## Why these replace `../full_cohort_splits/`

The old splits grouped targets by RCSB 30% cluster ids, but the ids were fetched on different dates for
different batches (original 146 and batch 1 on 2026-10-15, batch 2 from the VoroIF-GNN cache, batch 3 on
2026-11-03) and the RCSB renumbers them between weekly updates. Homologs across batches were therefore missed:
48 target pairs in the cohort are the same complex (>= 95% identity on both chains, e.g. 1KAC/1P6A,
2WP3/3KNB, 7YTT/7YTU), and in the old stratified_fold2 used by the cohort-size comparison, 39 of the 76 test
targets have a homolog in its training set by the criterion below.

## Homology

`../sequence_homology/chain_pairs.csv` (made by `sequence_homology_groups.py`): every chain of every protonated
native (observed residues, 1,126 chains) aligned against every chain of the other targets with Smith-Waterman
(BLOSUM62, gap open 11, extend 1). Two targets are homologous if any pair of their chains has

* identity >= 30% over the aligned columns,
* alignment covering >= 80% of the shorter chain, and
* E <= 1e-3 (shorter chain searched against all 1,126 chains; BLAST's gapped Karlin-Altschul parameters).

Groups are connected components of that graph. **Every target with a homolog anywhere in the cohort is pinned
to train** (the strict policy of the old splits): 364 pinned, 199 eligible for val/test. All 48 duplicate
complexes are pinned. The E-value filter matters: without it, chance ~33% matches over ~57 residues link 515
of the 563 targets.

| source | eligible for val/test | pinned to train |
|---|---|---|
| original_146 | 43 | 103 |
| batch1 | 83 | 121 |
| batch2 | 41 | 90 |
| batch3 | 32 | 50 |

## Splits

Each scheme is a 5-fold partition of the 199 eligible targets (every one in test exactly once); validation is
drawn from the non-test eligible targets. `--val-fraction 0.07` makes validation about the size of a test fold.
Typical fold: train 483, val 40, test 40.

## Checks (2026-12-03)

* `make_full_cohort_splits.py --homology rcsb` reproduces `../full_cohort_splits/` byte for byte, so only the
  homology source changed.
* No val or test target in any manifest has a homolog (criterion above) in train or elsewhere in val/test.
* Looser definition, any alignment with E <= 1e-3 regardless of identity or coverage (distant homologs):
  5-11 of the ~80 val+test targets per fold still match a training target.
