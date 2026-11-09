# Cohort-size comparison: batch-1 cohort (350) vs full cohort (563)

Does adding batches 2 and 3 (213 targets) to training improve the rank model on targets with no homolog anywhere in
the cohort? Six GPU runs: the recipe chosen so far (arm A of `HOMOLOG_FREE_FOLD4.md`: `configs/gate_rank.toml`, rank-loss
weight 0.3, 2 targets × 8 decoys, 10 epochs, no ESM2) × seeds 7/17/27 × two arms that share validation and test.

| arm | train | val | test |
|---|---|---|---|
| `batch1_cohort` | 285 (117 original + 168 batch 1) | 51 | 76 |
| `full_cohort` | 436 (the same 285 + 98 batch 2 + 53 batch 3) | same 51 | same 76 |

Val: 14 original, 15 batch 1, 10 batch 2, 12 batch 3. Test: 15 original, 21 batch 1, 23 batch 2, 17 batch 3.

## The split

`gate_run/full_cohort_splits/stratified_fold2.json` (`make_full_cohort_splits.py`, strict homolog policy): every target
sharing a 30% chain cluster with any other of the 563 is in train in every fold, so no validation or test target has a
homolog in either arm's training set. `make_cohort_size_manifests.py` takes the fold's train split as is
(`full_cohort`) or keeps only its original and batch-1 targets (`batch1_cohort`); val and test are untouched.

**Why fold 2.** It reuses the fewest targets whose results were already read: 12 of its 76 test targets were in a test
set read before (expanded fold 1 or homolog-free fold 4), and 7 in a validation set. Folds 0/1/3/4 have 12/21/17/22
test targets read before. Report test results with and without those 12.

**What this measures.** More data and different data at once: the full arm has 151 more training targets, and all of
them come from batches 2 and 3. A size-matched control (285 targets drawn from all 436) would separate the two; it is
not part of this run.

## Running

From the repository on a Bouchet login node, after pulling:

```bash
bash cluster/submit_cohort_size_comparison.sh audit
bash cluster/submit_cohort_size_comparison.sh train
```

- `audit`: one 1-CPU task per batch-2/3 graph (213), the same `audit_expansion_graphs.py` checks that made the batch-1
  lists, writing `gate_run/cohort_size_comparison/model_lists/<pdb>.txt` and `audit/<pdb>.json`. Audited targets are skipped
  on a rerun.
- `train`: links the original (`full_pooling_repaired`) and batch-1 (`dataset_size_comparison`) model lists into the same
  directory, checks every graph and list, builds one symlink data directory and staged manifest per arm, and submits two
  3-task arrays of `cluster/train_gate_config.slurm`. `DRY_RUN=1` previews; `RUNS="full_cohort"` submits one arm;
  `AUDIT_DEPEND=<audit job>` submits right away with an `afterok` dependency on the audit.
- Results: `gate_run/cohort_size_comparison/<arm>/gate_rank_seed<seed>/`.

## Cost

One GPU, 8 CPUs (main + 7 loader workers), 80 GB per run, as before. Epoch time scales with training graphs: ~460k in
`batch1_cohort` (~3.7 h/epoch) and ~745k in `full_cohort` (~6–6.5 h/epoch, ~65 h for 10 epochs), estimated from homolog-free
fold 4 (205 min/epoch for ~421k graphs). The walltime is 7 days, not 3. Validation every 6,000 steps (`batch1_cohort`) and
10,000 (`full_cohort`) keeps both at ~5 validations per epoch.

## Decision rule (fixed in advance)

Checkpoints are chosen on validation within each run, as always. Compare the arms on validation and test together
(there is no arm to choose; the question is whether the full cohort helps): DockQ MSE, ⟨ρ⟩ and top-1, paired per target with
bootstrap intervals, by source group (original / batch 1 / batch 2 / batch 3), and the 3-seed ensembles. Also the
worst-target scorecard, GATE vs ZRank2, and the 3:1:1 rank fusion with weights re-checked on validation.

## Verification

- Manifests: both arms hold identical validation and test target lists; `batch1_cohort` train ⊂ `full_cohort` train; all
  563 targets appear in `full_cohort`, 412 in `batch1_cohort`.
- Submit script, against a mock tree with stub `sbatch` and the real `train_gate.py` checking the arguments: train refuses
  before the audit (426 missing lists); audit submits 213 tasks and, once they exist, skips them; train links 146 + 204
  lists, builds 412 / 563 data links, writes staged manifests with identical val/test, and refuses to reuse a run directory.
- On Bouchet (checked 8 Nov 2026): 417 expansion graphs in `/gpfs/boyd/.../ppi_expansion_graphs`, 146 originals, 350
  existing model lists. Not yet run there.
