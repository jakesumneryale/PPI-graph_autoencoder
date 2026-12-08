15/15 runs final. Seed mean ± SD, pooled over the folds.

| split | targets | MSE | ⟨ρ⟩ | top-1 | high AUC | ensemble ⟨ρ⟩ | ensemble top-1 |
|---|---|---|---|---|---|---|---|
| validation | 199 | 0.0351 ± 0.0009 | 0.739 ± 0.008 | 0.648 ± 0.022 | 0.889 ± 0.006 | 0.752 | 0.663 |
| test | 199 | 0.0379 ± 0.0011 | 0.729 ± 0.007 | 0.612 ± 0.020 | 0.878 ± 0.005 | 0.745 | 0.628 |

| test group | targets | ⟨ρ⟩ | top-1 | ensemble ⟨ρ⟩ |
|---|---|---|---|---|
| Original | 43 | 0.753 ± 0.020 | 0.551 ± 0.010 | 0.771 |
| Batch 1 | 83 | 0.724 ± 0.003 | 0.611 ± 0.029 | 0.739 |
| Batch 2 | 41 | 0.686 ± 0.004 | 0.584 ± 0.038 | 0.702 |
| Batch 3 | 32 | 0.768 ± 0.008 | 0.734 ± 0.038 | 0.778 |

Test, raw-score ⟨ρ⟩ (more negative is better), PPI-GATE ensemble vs the classical functions:

| method | ⟨ρ⟩ | Δ vs PPI-GATE | 95% CI | PPI-GATE wins | other wins |
|---|---|---|---|---|---|
| Rosetta | -0.365 | +0.380 | [+0.344, +0.415] | 183 | 11 |
| ZRank2 | -0.707 | +0.037 | [+0.018, +0.056] | 132 | 32 |
| PyDock | -0.654 | +0.090 | [+0.057, +0.126] | 121 | 49 |

PPI-GATE ⟨ρ⟩ = -0.744 on 196 of the 199 test targets (the rest lack classical scores).
Worst test target: 7EKH (ρ = -0.27).
Rank fusion chosen on validation: 4:1:1.