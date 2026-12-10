# Feature ladder on the full 563-target cohort

Replaces `gate_run/feature_ladder_full` (September 2026) as the ablation the manuscript reports. That run is still
the only cumulative feature ladder we have, and it is out of date in two ways at once: it trains on the original
146 targets with 29 test targets, and it uses the pre-rank recipe whose checkpoints all land at epoch 1-2
(`CAUSE_ABLATION_FULL.md`). This run fixes both.

```bash
bash cluster/submit_feature_ladder_cohort.sh train     # stage + submit (chains the later chunks)
bash cluster/submit_feature_ladder_cohort.sh status    # progress
bash cluster/submit_feature_ladder_cohort.sh next      # CHAIN=0: submit the next chunk of every idle run
```

## Design

Five cumulative rungs, seeds 7/17/27, on **one fold** of `gate_run/full_cohort_splits_seq30`.

| rung | adds | node features | edge features |
|---|---|---|---|
| `core` | — | `aa_type, chain, interface_nodes` | `interface_edges, ca_dist` |
| `degree` | $k_i$ | `+ interface_node_degree` | |
| `rsasa` | ${\rm Z}_i$ | `+ rsasa_i_node` | |
| `voronoi` | $A$ | | `+ voronoi_contact_area, voronoi_contact_missing` |
| `electrostatics` | $V_{es}$ | | `+ v_es` |

`edge_recon_features` is pinned to `interface_edges,ca_dist` on every rung, so the reconstruction half of the loss
is identical throughout and only the encoder's inputs change. The Voronoi area is log1p'd then z-scored; `v_es` is
signed, so it is z-scored only. Every rung passes `--edge-feature-transforms` and `--standardize-edge-features`
explicitly, empty on the rungs below `voronoi`: `configs/gate_rank.toml` sets both for the full feature set and the
config supplies argparse's defaults, so a rung that merely drops `voronoi_contact_area` from `--edge-features`
inherits a transform for a feature it does not use and dies in `ProteinGraphHDF5Dataset`.

**One fold, not five.** The ladder needs a paired comparison between feature sets on a common test set, not
coverage of all 199 eligible targets. A 5-fold ladder would be 60 runs (~4,900 GPU-hours) to answer the same
question. `FOLD=1` is the default because its per-seed test $\langle\rho\rangle_t$ of 0.731 is the closest of the
five folds to the pooled 0.729, so the ladder's absolute numbers line up with the headline; it holds out 40 test
and 39 validation targets, none with a homolog in training.

**The top rung is not retrained.** `electrostatics` *is* the production recipe, so
`gate_run/cv_production/fold1/gate_rank_seed{7,17,27}` already are that rung. Reusing them saves 3 of 15 runs and,
more usefully, anchors the ladder to the number the paper reports — the old ladder topped out at
$\langle\rho\rangle_t = 0.644$ against a headline of 0.745, which is awkward to explain in the text. The `train`
stage verifies those three runs exist and were 10-epoch rank-0.3 runs before submitting anything.

**Everything else matches `cv_production` exactly:** `configs/gate_rank.toml`, `EPOCHS=10`, rank-loss weight 0.3,
2 targets x 8 decoys, `--val-every-steps 10000`, all 563 graphs staged as symlinks, model lists from
`gate_run/cohort_size_comparison/model_lists`. `EPOCHS` sets the cosine schedule, so the `train` stage refuses any
value other than 10 — a different budget would make the reused top rung incomparable.

**The code is pinned to the top rung's commit.** The branch `feature-ladder-cohort` is cut from `5ffd36d`, the
commit `cv_production` was trained at, so the 12 new runs and the 3 reused ones share byte-identical
`train_gate.py` and `protein_hdf5_dataset.py`. The five later commits on `cv-production` refactor both files for
the next-generation arms; their new paths are gated off by default, but the ladder needs none of them and a paired
comparison should not depend on that being true.

## Cost

12 GPU runs x 10 epochs at ~8.2 h/epoch (measured in `CV_PRODUCTION_SUMMARY.md`) = **~985 GPU-hours**, about 80% of
the production CV. Chunked at 5 epochs, that is 24 jobs of ~41 h, inside the 3-day limit, each one GPU + 8 CPUs
(main + 7 loader workers) + 80 GB. Chunks are chained with `afterok` and every run resumes from
`resume_state.pt`, so a pre-empted or failed chunk is just resubmitted.

If GPUs are short, `SEEDS="7 17"` drops it to 8 runs (~660 h) at the cost of the seed band in the figure, and
`RUNGS="core electrostatics"` gives the end-to-end effect alone in 3 runs (~246 h).

## Reading it

Point `gate_run/build_feature_ladder_full_notebook.py` at `gate_run/feature_ladder_cohort` with the three
`cv_production/fold1` runs added as the `electrostatics` rung. The manuscript figure is
`/scratch/gate_paper/fig_results/make_fig_ablation.py`; only its `SRC` needs changing once the new
`*_analysis/` directory exists.

The paper reports: $\langle\rho\rangle_t$ and top-1 DockQ per rung with the seed spread, the paired per-target
$\Delta\langle\rho\rangle_t$ for each step with bootstrap CIs over targets, and the cumulative core-to-full effect.
On the old ladder every single step's CI crossed zero and only the cumulative effect was resolved; with 40 test
targets instead of 29 the per-step intervals should tighten by roughly 20%, which may or may not be enough.
