# Production 5-fold cross-validation (full cohort, sequence-homology splits)

The final GATE numbers: the rank recipe (arm A of `HOMOLOG_FREE_FOLD4.md`, as in the cohort-size full arm:
`configs/gate_rank.toml`, rank-loss weight 0.3, 2 targets × 8 decoys, no ESM2) trained on each of the 5 stratified folds
of `gate_run/full_cohort_splits_seq30`, seeds 7/17/27 by default. Every one of the 199 targets with no homolog in the cohort
is a test target exactly once; each fold trains on ~483 targets with ~40 for validation and ~40 for test.

## Epochs: 10 (cosine schedule over 10)

* Cohort-size full arm (436 training targets, 10 epochs): the validation DockQ MSE that selects the checkpoint was best at
  epochs 5, 2 and 6 (seeds 7/17/27) and flat afterwards (0.038–0.041), while training DockQ MSE kept falling
  (0.044 at epoch 2 to 0.025 at epoch 10), i.e. the DockQ head overfits after ~5 epochs.
* Dataset-size comparison, 20-epoch cosine runs: every best validation checkpoint came by epoch 12, and the 10-epoch
  control matched them on test (`RANK_SWEEP_EXPANDED.md`).
* Validation reconstruction loss still falls slowly at epoch 10 (~0.002/epoch), but it does not select checkpoints.

30–50 epochs would cost 3–5× the GPU time for checkpoints that are almost never selected. `EPOCHS` fixes the length of the
cosine schedule, so it must be chosen before training starts; a run cannot be extended afterwards.

## Seeds: 3

Seed-to-seed differences are large (best epoch 2 vs 6 in the same arm), and the 3-seed ensemble improved ⟨ρ⟩ by 0.01–0.02
and MSE by ~0.002 in every comparison so far, more than any recipe change; the ensemble is the production model. Runs are
submitted seed by seed (all folds of seed 7 first), so a complete 1-seed CV finishes first if GPUs are scarce.

## Chunked jobs

Each run trains in chunks of 5 epochs, each chunk its own Slurm job on `pi_co54` (`cluster/train_gate_chunk.slurm`):

* `train_gate.py` writes `resume_state.pt` at every epoch end (model, optimizer, cosine-schedule position, best checkpoint
  and its validation MSE, sampler epoch, RNG states, history), and `--resume` continues from it. A chunk that dies part-way
  is simply submitted again and continues from its last finished epoch.
* `--stop-after-epoch N` ends the job after epoch N. If N is before the last epoch, the best checkpoint so far (chosen on
  validation) is evaluated on validation and test into `epochNN/`, as `--snapshot-epochs` does. The last chunk does the
  usual final evaluation (test + reconstruction) in the run directory.
* Slurm mails at the end (or failure) of every chunk: job names `cv_f<fold>_s<seed>_e<epoch>` say which run and chunk.
  Mail goes to the address on file for the account unless `MAIL_USER` is set.
* Verified locally (CPU, `test_anti_memorization.py::test_chunked_resume_reproduces_an_uninterrupted_run`): 3 epochs
  in one job and 1 + 1 + 1 epochs with resume give identical history, validation steps, checkpoint weights and
  predictions, for the rank/CAPRI arm and an EMA/adversary arm, including after a simulated job that died mid-epoch.
  On the GPU, runs are not bit-reproducible anyway (scatter operations), but every piece of training state carries over.

**Look at the `epochNN/` test results, but decide nothing on them**: checkpoints are chosen on validation within each run,
and the epoch budget is fixed in advance.

## Running

From the repository on a Bouchet login node, after pulling (needs the cohort-size comparison's `model_lists/`, which
holds all 563 lists):

```bash
DRY_RUN=1 bash cluster/submit_cv_production.sh train   # print the sbatch commands
bash cluster/submit_cv_production.sh train             # stage data + manifests, submit every chunk (afterok chain)
bash cluster/submit_cv_production.sh status            # epochs done, best validation so far, queued jobs
CHAIN=0 bash cluster/submit_cv_production.sh train     # alternative: submit only chunk 1 of each run ...
bash cluster/submit_cv_production.sh next              # ... and start the next chunk of every idle run by hand
```

`SEEDS`, `FOLDS`, `EPOCHS`, `CHUNK` and `TIME` override the defaults (`7 17 27`, `0 1 2 3 4`, 10, 5, 3 days per chunk).
`next` also restarts a chain that a failed chunk broke. Results: `gate_run/cv_production/fold<k>/gate_rank_seed<s>/`.

## Cost

~9 h per epoch (cohort-size full arm: 8.1 h mean, 9.1 h max for 749k training graphs; a fold here has ~830k), so ~46 h
per 5-epoch chunk (3-day walltime) and ~4 GPU-days per run: ~1,400 GPU-hours for 15 runs, ~460 for one seed.
One GPU, 8 CPUs (main + 7 loader workers) and 80 GB per job, as before.

## Analysis (fixed in advance)

Per fold and pooled over the 199 test targets: DockQ MSE, ⟨ρ⟩ and top-1, per seed and for the 3-seed ensemble; by
source (original / batch 1 / batch 2 / batch 3); GATE vs ZRank2, PyDock and Rosetta on the same decoys; the worst-target
scorecard; the rank fusion with weights chosen on validation.
