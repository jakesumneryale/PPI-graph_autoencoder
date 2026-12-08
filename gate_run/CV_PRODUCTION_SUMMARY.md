# PPI-GATE production 5-fold CV — summary for another agent

Written 2026-12-07, finalised 2026-12-08 with all 15 runs complete. Everything below is measured, not planned. The model is called **PPI-GATE** in paper text
and figures; code, directories and CSV columns keep the bare name `gate`.

## 1. What was run

5 folds x 3 seeds (7, 17, 27) = 15 runs of the **rank recipe**: rank-loss weight 0.3, 2 targets x 8 decoys per
batch, 10 epochs with cosine schedule, no ESM2 features. Node features
`aa_type, chain, interface_nodes, interface_node_degree, rsasa_i_node`. Trained on Bouchet
(`~/project_pi_co54/jas485/PPI-graph_autoencoder`, branch `cv-production`), chunked and resumable
(`--stop-after-epoch`, `--resume`, `resume_state.pt`). Jobs 35618645-74, submitted 2026-12-03.

Cost: **1,229 GPU-hours**, 8.2 h/epoch, ~75-85 h per run.

Status: **all 15 runs final** (the last two, fold 3 seeds 7 and 17, finished 2026-12-07 and both kept epoch 4
as their best validation checkpoint, so every number below is unchanged from the 13-run reading). Every run's
best checkpoint fell at **epoch 2-7**, never 9 or 10, which confirms the 10-epoch budget was enough.

## 2. The homolog split (this is the part that matters)

Splits live in `gate_run/full_cohort_splits_seq30/` (made 2026-12-03 by `make_full_cohort_splits.py
--val-fraction 0.07`). **Do not use `gate_run/full_cohort_splits/`** — those grouped targets by RCSB 30%
cluster ids that were fetched on different dates per batch and that RCSB renumbers weekly, so cross-batch
homologs were missed. In the old `stratified_fold2` (used by the cohort-size comparison), 39 of 76 test
targets have a training homolog.

**Homology definition.** Every chain of every protonated native (1,126 chains over 563 targets) aligned
against every chain of every other target with Smith-Waterman (BLOSUM62, gap open 11, extend 1), in
`gate_run/sequence_homology/chain_pairs.csv`. Two targets are homologous if any chain pair has

* identity >= 30% over the aligned columns,
* alignment covering >= 80% of the shorter chain, and
* E <= 1e-3 (gapped Karlin-Altschul).

The E-value filter is load-bearing: without it, chance ~33% matches over ~57 residues link 515 of 563 targets.

**Policy: strict.** Any target with a homolog anywhere in the cohort is pinned to train. That leaves

| source | eligible for val/test | pinned to train |
|---|---|---|
| original_146 | 43 | 103 |
| batch1 | 83 | 121 |
| batch2 | 41 | 90 |
| batch3 | 32 | 50 |
| **total** | **199** | **364** |

All 48 duplicate complexes in the cohort (>= 95% identity on both chains, e.g. 1KAC/1P6A, 2WP3/3KNB,
7YTT/7YTU) are pinned. The 5 test folds partition the 199 eligible targets, each a test target **exactly
once**; validation is drawn from the non-test eligible targets. Typical fold: 483 train / 40 val / 40 test.
Verified: no val or test target in any manifest has a homolog in train or elsewhere in val/test. Under a
looser definition (any alignment with E <= 1e-3, ignoring identity and coverage), 5-11 of the ~80 val+test
targets per fold still match something in train.

The manifests actually trained on (`cv_production/staged/stratified_fold{k}.json`) were verified
target-for-target identical to the local `full_cohort_splits_seq30` copies.

## 3. Headline results

All 199 homolog-free test targets, each predicted by a model trained without it **or any homolog of it**:

| | per seed | 3-seed ensemble |
|---|---|---|
| DockQ MSE | 0.0379 +- 0.0011 | **0.0361** |
| mean within-target rho | 0.729 +- 0.007 | **0.745** |
| top-1 (true DockQ of top-ranked decoy) | 0.612 +- 0.020 | 0.628 |
| high-quality AUC (DockQ >= 0.80) | 0.878 +- 0.005 | 0.884 |

Validation is slightly easier (ensemble rho 0.752, top-1 0.663). By source (ensemble rho): batch3 0.778,
original 0.771, batch1 0.739, batch2 0.702.

**Variance decomposition** — almost all of it is between targets: SD over targets 0.200, over seeds within a
target 0.040, over fold means 0.022, over pooled seed means 0.007.

## 4. Against the other scoring functions

196 of the 199 test targets (3 lack usable score tables; `2oul`, `2wmp`, `3qc8`, `3k9p` are excluded because
their relaxed decoys are not the ones scored here). Raw-score Spearman rho with DockQ, PRE-paper sign
convention: **more negative is better**, so predicted DockQ and other higher-is-better scores are negated.
All seven methods cover all 196 targets, so this is an exact like-for-like comparison.

| method | test <rho> | SD | delta vs PPI-GATE | 95% CI | wins |
|---|---|---|---|---|---|
| **PPI-GATE** | **-0.744** | 0.193 | — | — | — |
| ITScorePP | -0.718 | 0.151 | +0.026 | — | — |
| ZRank2 | -0.707 | 0.164 | +0.037 | [+0.018, +0.056] | 132 to 32 |
| PyDock | -0.654 | 0.281 | +0.090 | [+0.057, +0.126] | 121 to 49 |
| Deeprank-GNN-ESM | -0.622 | 0.276 | — | — | — |
| VoroIF-GNN | -0.590 | 0.169 | — | — | — |
| VoroMQA | -0.493 | 0.307 | — | — | — |
| Rosetta | -0.365 | 0.226 | +0.380 | [+0.344, +0.415] | 183 to 11 |

PPI-GATE beats ZRank2 on 155 of 196 targets. Validation gives the same ordering. Two things worth carrying
forward: **ITScorePP, not ZRank2, is the runner-up** on this cohort (the manuscript has been framed against
ZRank2), and ITScorePP has the tightest spread of any method (SD 0.151 vs PPI-GATE's 0.193) — it fails less
badly on its worst targets.

The bootstrap CIs, head-to-head counts, the worst-target scorecard and rank fusion are computed with ZRank2,
PyDock and Rosetta only; the four extra functions are in the average-rho figure and its tables.

**Rank fusion.** Weighted average of within-target ranks, weights chosen on validation only (largest
validation rho among weightings harming at most 15% of validation targets by > 0.02). Chosen: **4:1:1
(PPI-GATE : ZRank2 : Rosetta)**. On test it adds +0.016 rho [+0.011, +0.021] and **+0.170 top-1 (0.64 ->
0.81)**, helping 50 targets and harming 6.

## 5. Failure mode and worst targets

The recurring failure is a **flat prediction**, not a wrong ordering: the model emits ~0.15 for every decoy of
the target. 13 of 199 targets have spread ratio (predicted SD / observed SD) below 0.25. Predictions are also
compressed overall — they rarely exceed ~0.8 even where observed DockQ does.

Worst test target: **7EKH** (batch3, fold 0, rho -0.27). It is a seed disagreement rather than a consistent
failure (seed 17 +0.03, seed 27 -0.54), nearly flat (spread 0.20), 596-residue chain, and all three classical
functions beat it there. Next worst: 4CRW (0.01), 2V8S (0.04), 1ZHI (0.08) — all flat.

## 6. Pitfall to avoid when re-analysing

**Validation targets repeat across folds**: 133 unique targets fill 200 validation slots, each scored by a
different fold's model. Any per-target quantity must be keyed `fold:target` (`tkey` in the notebook) and never
pooled by `target_id` alone, or predictions from different models get merged. Test targets are unique, so the
headline numbers were never exposed to this. Decoy names (`graph_name`, e.g. `complex.12575_9`) merge directly
against the extra-score CSVs' `model` column; the 19 older original score tables instead name models
`relaxed_<pdb>_model_N` while the h5 uses `<set>_<pdb>_model_N`, so those need a prefix rename.

## 7. Where everything is

| what | path (under `/scratch/PPI-graph_autoencoder/gate_run/`) |
|---|---|
| pulled results, 854 MB | `cv_production/fold{0-4}/gate_rank_seed{7,17,27}/` |
| pull script | `pull_cv_production_results.sh` |
| notebook builder | `build_cv_production_notebook.py` |
| executed notebook | `analyze_cv_production.ipynb` |
| figures, CSVs, `readout.md` | `cv_production_analysis/` (35 files) |
| splits | `full_cohort_splits_seq30/` (+ its `README.md`) |
| homology pairs | `sequence_homology/chain_pairs.csv` |
| extra scores (VoroMQA, VoroIF-GNN, ITScorePP, Deeprank-GNN-ESM), 563 targets | `/scratch/ppi_target_expansion/results/extra_scores_20261203/<tool>/<pdb>.csv` |

Key figures: `fig7a_style_average_rho` (all 7 methods, validation and test),
`test_all_targets_predictions` (199 observed-vs-predicted panels, ensemble),
`gate_vs_zrank2_per_target`, `calibration`, `rho_by_fold_and_source`, `learning_curves`.

Nothing from this analysis is committed to git.
