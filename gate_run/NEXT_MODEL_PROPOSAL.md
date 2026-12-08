# Next-generation PPI-GATE: packing inputs, decomposed supervision, ranking objectives, and an E(3) variant

Drafted 2026-12-08. Design document, nothing implemented. Written against the production 5-fold CV result
(⟨ρ⟩ 0.745, top-1 0.628 on 199 homolog-free targets; see `CV_PRODUCTION_SUMMARY.md`).

## 0. The problem this has to solve

From the production run:

* 34 of 199 test targets have a top-1 pick with DockQ < 0.1 although acceptable decoys exist. On those 34,
  VoroIF-GNN gets 0.659 and Rosetta 0.580 while PPI-GATE gets 0.025. On the other 165 we get 0.764 against
  VoroIF's 0.848.
* On the 34, the whole head of our list is wrong (median true DockQ of our top-5 = 0.188, top-20 = 0.274), all
  three seeds fail independently, and the ensemble is *worse* than any single seed (0.025 vs 0.136/0.095/0.073).
* ⟨ρ⟩ within the top decile of true DockQ is **0.306**. We order the full range well and the top badly.
* Our pick is quieter when wrong: top predicted value 0.594 on the 34 vs 0.721 elsewhere.

Two conclusions drive everything below. (a) The failures are concentrated where packing/physics scores succeed
and topology-only scores fail, so inputs are implicated, not only the loss. (b) We have almost no training
signal in the near-native regime, so no loss can teach what the batch never shows.

## 1. Packing features (residue level, fits the current graph)

Current node features: `aa_type, chain, interface_nodes, interface_node_degree, rsasa_i_node`. Nothing in that
list reports whether the two surfaces actually fit. Proposed additions, all computable with `freesasa` + numpy
(the EGCN wrapper already uses freesasa) and none of them Voronoi-derived:

**Node (per residue)**

| feature | definition | why |
|---|---|---|
| ΔSASA_total | SASA(isolated chain) − SASA(complex) | the classical burial measure; interface size per residue |
| ΔSASA_apolar / ΔSASA_polar | the same, split by atom type | hydrophobic burial drives real interfaces |
| shell counts | heavy atoms of the *other* chain within 4 / 6 / 8 Å | over- and under-packing, cheap density proxy |
| clash count, soft clash energy | pairs below (r_i + r_j − 0.4 Å); linear or LJ-repulsive penalty | ZDOCK poses clash; the model currently cannot see it |
| H-bond / salt-bridge counts | geometric criteria (donor-acceptor ≤ 3.5 Å, angle ≥ 120°; charged pairs ≤ 4 Å) | chemistry of the contact, no force field needed |
| burial asymmetry | buried apolar area / buried total area | distinguishes real cores from polar smears |
| own-chain neighbour count | heavy atoms of the same chain within 8 Å | says whether the pose buries something that should stay exposed |
| local normal · direction to partner | normal from neighbouring Cα; dot with vector to nearest other-chain residue | crude convex-into-concave complementarity |

**Edge (cross-chain pairs only)**

| feature | definition |
|---|---|
| distance RBF | 16 Gaussians, 2–12 Å |
| pairwise buried area | SASA(i alone) + SASA(j alone) − SASA(i,j together), the area each pair occludes from the other |
| contact chemistry | one-hot: apolar-apolar, polar-polar, charged-opposite, charged-same, aromatic |
| clash flag | any atom pair below the vdW sum |

The pairwise-buried-area edge feature is the honest alternative to a Voronoi face area: it measures the same
physical thing (how much surface the two residues hide from each other) from solvent accessibility rather than
from a tessellation, so it is ours and not a reimplementation of VoroIF's input layer.

Cost: one extra freesasa pass per decoy over the interface subgraph. At ~1,900 decoys × 563 targets this is a
cluster array job of the same shape as the extra-scoring runs.

## 2. Dense supervision: predict the parts of DockQ and compose them analytically

VoroIF-GNN (verified by reading the shipped package in Voronota 1.29.4816, not the paper) predicts one
CAD-derived pseudo-energy per inter-residue contact and takes the **plain sum** as the global score. That gives
dense signal but an extensive, unbounded score, which is why it ranks the best pose well (top-1 0.815) and the
whole list badly (⟨ρ⟩ −0.590).

**Proposal: supervise the sufficient statistics of DockQ itself, and compose them with the real formula.**

DockQ = (Fnat + scaled(iRMSD) + scaled(LRMSD)) / 3. Each part has a dense structural counterpart:

1. **Per-edge contact state.** Build cross-chain edges from the union of the decoy's contacts and the
   *native's* contacts. Label each edge three ways: native contact recovered, non-native contact formed, native
   contact missing. Predict the three-way distribution per edge.
   → `Fnat_pred = Σ p(recovered) / |native contacts|`, exactly the definition, so the aggregation is arithmetic,
   not learned.
2. **Per-node interface deviation.** For each interface residue, the distance from its native position after
   interface superposition.
   → `iRMSD_pred = sqrt(mean(d_i²))`.
3. **Rigid-body error.** The single transform relating decoy to native (see §4) gives LRMSD.
   → `DockQ_pred = DockQ_formula(Fnat_pred, iRMSD_pred, LRMSD_pred)`.

Why this beats a learned sum:

* **Scale-free by construction.** Fnat is a fraction, so a large mediocre interface cannot outscore a small
  near-native one — the failure mode built into VoroIF's extensive sum.
* **Hundreds to thousands of labels per decoy** instead of one, from the native alone, no new tooling.
* **Interpretable output**: a predicted native-contact map per decoy. That is a figure, and a direct diagnostic
  for the 34 failures (do we hallucinate a plausible contact map in the wrong basin, or is the map diffuse?).
* **Free confidence**: entropy of the predicted contact map, or the spread of per-node deviations. Low
  confidence is the abstention signal for routing hard targets to a consensus.
* **It is a different scientific claim** from VoroIF: they predict local goodness and sum; we predict the
  components of the metric and compose them. Nobody I could find does this for interfaces.

Related work this sits against: per-residue lDDT heads are standard in monomer EMA (GCPNet-EMA, GraphQA) and
EGR uses per-residue lDDT-Cα for complexes; AlphaFold's pLDDT/PAE are the same idea for prediction confidence;
the CASP16 MQA review notes AF3's finer-grained per-atom estimates improved accuracy estimation. What is absent
from all of them is *analytic composition into the evaluation metric*. Also absent, and worth stating as an
open question we would be answering: I found **no published ablation** showing dense per-residue supervision
actually improves the global score. Our 5-fold homolog-free CV is the right place to settle it.

**Stretch version.** A PAE-style pairwise interface error matrix: predict binned |d_ij(model) − d_ij(native)|
for interface residue pairs. Strictly richer than (1), gives a full confidence map, costs an O(n²) head over
interface residues only (~200², affordable).

## 3. Ranking objectives and sampling

### 3.1 Top-heavy sampling (do this first, it is nearly free)

Current: 2 targets × 8 decoys per batch, stratified over the DockQ range. With ~8% of decoys above DockQ 0.8,
a batch almost never contains two good poses, so the model is never asked to separate 0.85 from 0.92 — hence
top-decile ⟨ρ⟩ = 0.306. LambdaDockScore samples the same way (ten DockQ buckets, one pose each), so top-heavy
sampling appears genuinely untried in this niche.

Proposal: half of each target's decoys drawn from its top 10% by true DockQ, half from the rest, annealed from
uniform over the first 2 epochs. No new machinery, no new data.

### 3.2 Top-weighted objectives

**(a) Expected utility (Plackett-Luce), the one I would try first.** Within a target,

&nbsp;&nbsp;&nbsp;&nbsp;`L = − Σ_i softmax(s_i / τ) · DockQ_i`

As τ → 0 this is exactly top-1, so annealing τ turns the evaluation metric into a curriculum. No gain function
and no discount to tune.

**(b) LambdaLoss, as published for this task.** LambdaDockScore (arXiv 2610.00191) uses

&nbsp;&nbsp;&nbsp;&nbsp;`L = Σ_{q_i > q_j} Δq · Δrank · log(1 + e^{−(s_i − s_j)})`,
&nbsp;&nbsp;&nbsp;&nbsp;`Δq = |2^{q_i} − 2^{q_j}|`, `Δrank = |1/log(1+rank_i) − 1/log(1+rank_j)|`

with ground-truth ranks (weights fixed, not recomputed from the model's ordering), combined as
`0.5·L_original + 5.0·L_lambda`, lr 1e-4, 36 epochs, 10 decoys per complex per epoch.

Their result is a **caution, not a template**: on CAPRI their top-1 acceptable rose 30.4% → 31.9% but top-1
*high-quality* fell 7.2% → 1.4%, and they report no correlation metric at all, so the ρ cost is unknown. The
2^q gain rewards "acceptable vs garbage" rather than "best vs second best", which is the wrong end for us. If
we use it, use g(q) = q.

**(c) Ranking with hard negatives mined from our own top-k.** Each epoch, refresh a per-target shortlist of the
model's current top-20 and force those into the batch (retrieval-style, as in ANCE). This attacks the
catastrophic-basin failure directly: the wrong basin is exactly what the model currently ranks first.

**Ablation to run:** uniform pairwise (current) / LambdaLoss with 2^q / LambdaLoss with g(q)=q / expected
utility / expected utility + hard negatives, each with and without top-heavy sampling, reporting ⟨ρ⟩, top-1,
and top-1 on the 34-target hard subset. LambdaDockScore has no loss ablation, so this table is publishable on
its own.

### 3.3 Two heads

Regression head (MSE, keeps calibration and ⟨ρ⟩) and selection head (3.2, used for the pick). Report ρ from the
first and top-1 from the second. This removes the trade-off that currently forces one scalar to do both jobs.
EuDockScore trains a single binary classifier, DFMDock a single energy head — a two-head split with metrics
reported separately is a clean differentiator.

## 4. The E(3)-equivariant variant: score by predicting the correction field

### Idea

An equivariant GNN over interface residues whose primary output is a **per-residue correction vector**
Δx_i ∈ R³: where that residue must move to reach its native position after superposing the receptor chain.
The quality score is then derived from that field rather than regressed independently.

Decompose the predicted field into a rigid part and a residual:

&nbsp;&nbsp;&nbsp;&nbsp;`Δx_i = (R x_i + t − x_i) + r_i`

* the **rigid part** (R, t) is the docking transform error — its magnitude over the interface *is* ligand RMSD;
* the **residual** r_i is local/conformational error — its RMS is close to iRMSD.

So one equivariant head yields both of the geometric terms of DockQ, with the Fnat term coming from §2. The
score is an invariant function of (‖rigid part‖, RMS residual), not a free-floating scalar.

### Why equivariance earns its keep here

The target is a vector field, so an invariant network cannot produce it without hand-built frames. More
importantly the quantity we care about — "how far from native, and in which direction" — is geometric. A model
asked that question cannot satisfy it by memorising that large well-packed interfaces score highly, which is
the shortcut I suspect produces our 34 confident wrong basins.

### Architecture

* Nodes: interface residues plus a one-shell neighbourhood, Cα positions, with the §1 scalar features.
* Edges: k-NN within chain (k = 16) plus all cross-chain pairs under 12 Å, with the §1 edge features.
* Layers: 4–6 EGNN-style layers with coordinate updates (Satorras), skip connections, normalised relative
  displacements. EGR needed exactly that stabilisation (α/β skip strengths, ‖x_i − x_j‖ + C in the denominator
  with C = 1); copy those lessons.
* Heads: (i) correction field; (ii) per-edge contact state (§2.1); (iii) per-node deviation (§2.2);
  (iv) a scalar regression head for DockQ, as a baseline comparison against the composed estimate.

I would start with EGNN rather than EquiformerV2 (what EuDockScore used, 3 layers, lmax 2, 16 channels): we
have ~1M graphs and 8.2 h/epoch already, and a tensor-product network at this scale is a budget we have not
costed. Frame averaging is the fallback if coordinate-update EGNN proves unstable.

### Perturbed-native augmentation — the part that fixes the near-native blindness

Generate extra training poses by perturbing the native: σ_trans ∈ {0.1, 0.5, 1.0, 2.5} Å and σ_rot ∈ {1, 3, 7,
20}°, plus side-chain repacking at the larger σ. This costs no docking runs and manufactures exactly the
near-native population our ZDOCK ensembles lack. The correction field has an exact analytic target for these
poses by construction, and σ gives a built-in curriculum (train from large σ to small). LambdaDockScore's decoy
table (0.1 Å/1°, 1.0 Å/7°, 2.5 Å/20°, 220 perturbed + 50 sampled per complex) is a sane starting recipe.

### Honest positioning

* **EGR** (Morehead et al. 2022) already pairs E(3)-equivariant coordinate refinement with a per-residue
  lDDT-Cα head on protein complexes, trained with Huber on coordinates + MSE on lDDT, with Noisy-Nodes
  corruption. What it does *not* do: derive the quality score from the correction, supervise interface contact
  state, use any ranking loss, or evaluate top-1 selection by DockQ. Our claim must be the derivation and the
  ranking, not "equivariant refinement + assessment", which is taken.
* **DFMDock** and **DSMBind** use denoising/score matching for docking and binding energy; our use of the
  correction field as a *scoring* signal under a ranking objective is adjacent but distinct.
* **EuDockScore** is the closest equivariant scorer: EquiformerV2, residue-level, whole complex, binary
  cross-entropy on CAPRI-acceptable, plus DistilProtBert embeddings. It reports AUROC/AP/MCC/F1 and **no
  Spearman and no top-1**. An equivariant scorer evaluated on ⟨ρ⟩ *and* top-1 over 199 homolog-free targets is
  therefore an open slot.

### Risks

Equivariant layers are slower per epoch, and neither EGR nor EuDockScore showed equivariance dominating on
assessment; coordinate-update EGNNs are unstable without care; the correction field is defined only where
native correspondence exists (fine for our decoys, which are rigid-body poses of known chains); and the
perturbed-native poses are easier than ZDOCK poses, so the mix must be tuned or the model will overfit to
"small perturbation" statistics.

## 4b. Implementation status (2026-12-08)

All five are implemented and smoke-tested, as one fold x 3 seeds x 5 epochs per arm plus a baseline; see
`NEXT_GEN.md` for what was built, how to run it, and what is deliberately left out (perturbed-native
augmentation). Nothing has been submitted.

## 5. Order I would do it in

1. Top-heavy sampling alone — one training run, tells us how much of the top-decile deficit is sampling.
2. Expected-utility loss + two heads, on the same features — the cheapest shot at top-1.
3. Packing features (§1) — the hypothesis-testing run for the 34 failures.
4. Decomposed supervision (§2) on the existing architecture.
5. The E(3) variant (§4) with perturbed-native augmentation.

Every run reports ⟨ρ⟩, top-1, and top-1 on the 34-target hard subset, on the same 5-fold homolog-free CV, so
the numbers stay comparable with `CV_PRODUCTION_SUMMARY.md`.

## 6. The claim to decide before any of this

Rank fusion at 2:1:1 (PPI-GATE : ZRank2 : Rosetta) already gives ⟨ρ⟩ 0.757 **and** top-1 0.814, both better
than PPI-GATE alone and level with VoroIF-GNN's 0.815; at 1:1:1 top-1 is 0.823, which beats it outright. So
"best at everything" is already true of PPI-GATE + consensus. The open question is whether a *single model* can
match it, and that is the question the work above answers.
