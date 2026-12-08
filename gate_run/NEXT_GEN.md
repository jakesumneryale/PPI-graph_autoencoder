# Next-generation experiments: what was built and how to run it

Built 2026-12-08 from `NEXT_MODEL_PROPOSAL.md`. Five experiments plus a baseline, each **one fold (0) x 3 seeds
x 5 epochs**, so an arm is 3 runs instead of 15. Nothing is submitted; the commands below are for Bouchet.

## The arms

| arm | flags | what it tests |
|---|---|---|
| `baseline` | `--rank-loss-weight 0.3` | the production recipe on the same decoys, for reference |
| `sampling` | `--top-heavy-fraction 0.5 --top-heavy-warmup-epochs 2` | half of every chunk drawn from the target's top decile |
| `selection` | `--selection-loss-weight 0.5 --selection-head` | expected-utility objective on a second, ranking-only head |
| `packing` | `--use-packing` | 13 packing descriptors appended to the node features |
| `decomposed` | `--decomposed-weight 1 --composed-dockq-weight 1 --use-composed-dockq` | predict Fnat, iRMSD and LRMSD densely, compose DockQ analytically |
| `egnn` | `--architecture egnn --correction-weight 1 --correction-score-weight 1` | E(3)-equivariant encoder scored from its correction field |

Shared settings are in `configs/next_gen.toml`; the arm flags are in `cluster/submit_next_gen.sh`.

## Running it

```bash
# 0. the 146 original targets' natives are not yet on the cluster
rsync -a /scratch/ppi_target_expansion/results/target_interface_features/natives_H_original/ \
    bouchet:/gpfs/boyd/pi/pi_co54/jas485/extra_scoring/natives_H/

bash cluster/submit_next_gen.sh sidecars   # array of 563 tasks, about 10 min each
bash cluster/submit_next_gen.sh stage      # fold-0 manifest, restricted to targets that got a sidecar
bash cluster/submit_next_gen.sh train      # 6 arms x 3 seeds = 18 jobs
bash cluster/submit_next_gen.sh status
```

Every arm trains on exactly the same decoys (the sidecar model lists), so the comparison is like for like.
Budget: 18 runs x 5 epochs x ~8 h = roughly 700 GPU-hours, plus ~100 CPU-hours for the sidecars.

## What each piece is

### The data layer: `gate_run/next_gen/`

`geometry_features.py` and `build_geometry_sidecars.py` write one HDF5 per target, one group per decoy, with
rows in the graph's own node and contact order (checked by comparing the sequence and chain pattern, so a
mismatch is an error rather than silent misalignment):

| dataset | shape | what it is |
|---|---|---|
| `pos` | (N, 3) | C-alpha coordinates, for the equivariant encoder |
| `packing` | (N, 13) | the packing descriptors below |
| `node_dev` | (N,) | distance of each residue from its native position after superposing chain 1 |
| `target_shift` | (N, 3) | the same displacement as a vector in the model's own frame |
| `edge_native` | (E,) | 1 where that graph edge is also a contact in the native |

plus `fnat`, `irmsd`, `lrmsd` and `n_native_contacts` per decoy.

**The correctness check that matters**: `--check` recomputes DockQ from the parts and compares it with the
stored label. On four local targets the mean absolute error is 0.001-0.008 with r = 1.0000, which exercises
the node alignment, the chain assignment, the contact definition, the superposition and the formula at once.
The array job runs that check on every target and prints it.

Packing descriptors (none of them Voronoi-derived; all from solvent accessibility and neighbour geometry):
buried area total/apolar/polar, burial asymmetry, cross-chain heavy-atom counts at 4/6/8 A, own-chain
neighbour count, clash count, soft clash energy, hydrogen-bond count, salt-bridge count, and a
complementarity term (the residue's outward normal against the direction to its nearest cross-chain
neighbour). They are stored in physical units and divided by fixed scales (`PACKING_SCALES`) at load time, so
the node-reconstruction loss is not swamped by the area columns.

Solvent accessibility uses freesasa when it is importable and falls back to a numpy Shrake-Rupley otherwise,
so the cluster job has no new dependency.

### The training pieces: `next_gen.py`

* `TopHeavyGroupedBatchSampler` — the production grouped sampler with a share of every chunk reserved for the
  target's own top decile, ramped in over the warmup epochs. The number of batches per epoch is unchanged.
* `expected_utility_loss` — `-sum_i softmax(s_i / T) * DockQ_i` within a target. As T falls this becomes top-1
  itself, and the temperature is annealed geometrically over training, so the metric is its own curriculum.
* `lambda_rank_loss` — LambdaLoss as published for docking (arXiv 2610.00191), with the gain selectable:
  `linear` by default because their own 2**q gain dropped top-1 high-quality success from 7.2% to 1.4%.
* `SelectionHead` — a second scalar head so the regression head keeps its calibration while this one ranks.
* `DecomposedDockQHead` + `compose_dockq` — per-edge native-contact probability summed into Fnat (by its
  definition), per-residue deviation rooted into iRMSD, one scalar for LRMSD, composed with DockQ's own
  formula. Nothing is learned in the aggregation, and because Fnat is a fraction the estimate cannot be
  inflated by interface size, which is the failure mode of a learned sum over contacts.
* `CorrectionScoreHead` + `field_statistics` — the equivariant encoder's displacement field, split into its
  coherent part (the length of the mean displacement, which is the rigid-body error) and the residual spread,
  with the score read off those invariants.

`EGNN_model.py` now exposes that displacement as `output["correction"]`.

### Tests: `test_next_gen.py` (14, all passing)

The ones worth knowing about:

* **equivariance**: rotating and translating the input rotates the correction field and leaves the score
  unchanged (1e-4);
* **composition**: with perfect dense predictions `compose_dockq` returns DockQ's own value, and Fnat stays a
  fraction on a 400-contact interface with 10 native contacts;
* **selection**: expected utility prefers ranking the best decoy first and converges to the realised top-1
  DockQ as the temperature falls; LambdaLoss penalises a swap at the head of the list more than one at the
  tail;
* **sampling**: the epoch length is unchanged, the reserved slots come from the top decile, and the warmup
  ramps.

## What to look at in the results

Each run writes the usual `validation_predictions.csv` / `test_predictions.csv`, plus the arm's own columns:
`selection_score`, `composed_fnat/irmsd/lrmsd/dockq`, `correction_score/rms/coherent`. The new loss terms are
in `loss_history.csv` as `train_*` and `val_*`.

Report for every arm: mean within-target rho, top-1, **and top-1 on the hard subset** — the targets from the
production run whose top-1 pick had DockQ < 0.1 (34 of 199 there; whichever of them fall in fold 0's test
split). That subset is where the whole top-1 deficit lives, so an arm that lifts the average without touching
it has not solved the problem.

## Known limits

* Five epochs and one fold: enough to rank the arms, not a production number. Differences smaller than the
  seed spread (about 0.007 in mean rho) are noise.
* Fold 0's test split is 39 targets, so per-arm top-1 has a coarse resolution.
* The sidecars need the natives; the 146 original targets' natives have to be copied to the cluster first.
* The decoys are the existing ZDOCK ensembles. Perturbed-native augmentation, which is the other half of the
  equivariant proposal, is not built here.
