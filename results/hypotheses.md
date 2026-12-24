# Hypothesis verdicts

This is the original study's result record. The 2026-11-14 application extension
preserves these CSVs and adds independent outputs under `results/applications`,
`results/kernel_audit` and `results/quantum_verification`. D2 wins here are over the
listed original baselines; explicit classical density features now test the same
geometry. No computational quantum advantage follows from this table or from an
exponential explicit Fourier basis. See [the updated protocol](../docs/applications.md).

These are the six initial hypotheses from `PROJECT_PLAN.md`, written 2026-11-11 and committed together with the first results. Three were supported, one was half right, and two were wrong.

All numbers are mean ± std of test accuracy over stratified 5-fold cross-validation × 3 seeds (15 runs), unless stated. Every model in a comparison had the same tuning budget.

**Revisions (2026-11-21, branch `feature/quantum-model-improvements`).** Two changes to the quantum models, made after the first version of this table, update some numbers below; the first-version values are kept in `results/before_fixes/` and quoted where they changed. Stage 1 added a logistic loss, class weighting and a training-data decision threshold to the VQC's search space (same 10 trials); the VQC on D1 rose from 90.9% to 94.5%. Stage 2 lets the ZZ models on D1 tune an input scale (x → scale·x); see `docs/design_choices.md`, "Input scale". No verdict changed except H5, now "Supported" instead of "Supported, and more": the Fourier model matches or exceeds the VQC rather than clearly beating it. Classical models, splits, seeds and the tuning budget are unchanged.

| ID | Prediction | Verdict | Evidence |
| --- | --- | --- | --- |
| H1 | On medical data (D1), classical models match or beat every quantum model | **Supported** | Classical: 95.5% to 96.1% (4 features), 96.9% to 97.3% (8 features). Quantum kernel ties: 95.9% and 97.1%. VQC slightly behind: 94.5% and 94.6% (first version: 90.9% and 89.7%) |
| H2 | On quantum-structured data (D2), the quantum kernel beats the classical RBF kernel | **Supported** | 2 features: quantum kernel 100.0% vs RBF SVM 83.3%. 3 features: 100.0% vs 51.8% (chance is 50%) |
| H3 | Entangling (ZZ) encoding matters a lot on D2 and barely at all on D1 | **Half right** | D2: ZZ 100% vs angle 55% to 57%, as predicted. D1: ZZ did matter. At input scale 1 it hurt: VQC 65.2% vs 94.5% with angle; kernel 76.2% vs 95.9%. Tuning the input scale for ZZ recovers most of it (VQC 91.1%, kernel 94.2%), still below angle |
| H4 | Accuracy rises with depth, then falls as training stalls and noise builds up | **Not supported** | Accuracy rose slowly from 89% to 91% over depths 1 to 4 and never fell. Noise cost under 1 point. Gradients did shrink, but with qubit count, not depth |
| H5 | On D1, a classical model built from the circuit's sine-wave terms matches the VQC | **Supported** | The classical copy reproduces the trained VQC on unseen data with R² = 1.000. Trained on its own it matches or exceeds the VQC: 96.0% vs 94.5% with angle encoding at input scale 1, and 96.1% vs 94.5% when both models tune their own scale |
| H6 | On quantum states (D3), the QCNN needs fewer copies than a classical model | **Not supported** | Classical models matched or beat the QCNN at every budget, e.g. 100% vs 97.5% at 64 copies. On hard cases near the transition: 90% vs 59% at 1,024 copies |

## H1: classical wins on medical data

Source: `results/silver_d1.csv`.

| Model | 4 features | 8 features |
| --- | --- | --- |
| Logistic regression | 0.955 ± 0.019 | 0.969 ± 0.020 |
| SVM, RBF kernel | 0.960 ± 0.014 | 0.973 ± 0.014 |
| MLP, matched size (19 / 31 parameters) | 0.961 ± 0.014 | 0.970 ± 0.018 |
| Quantum kernel SVM, angle encoding | 0.959 ± 0.016 | 0.971 ± 0.015 |
| VQC, angle encoding (up to 25 / 49 parameters) | 0.945 ± 0.019 | 0.946 ± 0.025 |

- The quantum kernel is level with the classical models. With angle encoding its kernel is a product of cos² terms, a smooth similarity measure much like the RBF kernel, so this is expected.
- The VQC is 1 to 3 points behind (ROC-AUC 0.989 ± 0.009 and 0.986 ± 0.012, against 0.992 to 0.995 for the classical models), and going from 4 to 8 qubits did not help it.
- In the first version it was 5 to 7 points behind (0.909 ± 0.049 and 0.897 ± 0.034) while ranking patients nearly as well (ROC-AUC 0.984). Much of that gap came from where its decision threshold sat: it was trained with squared error on an output bounded in [−1, 1], with unbalanced classes. Choosing the threshold on training data lifts the default VQC from 88.8% to 92.1% (`results/check_vqc_threshold.csv`, seed 0). Stage 1 added the threshold, a logistic loss and class weighting to its search space, which closed most of the gap.
- More training data did not close the gap: the default VQC stays near 89% from 50 to 400 samples (`results/learning_curve_d1.csv`).

## H2: quantum wins on quantum-structured data

Source: `results/silver_d2.csv`.

| Model | 2 features | 3 features |
| --- | --- | --- |
| Logistic regression | 0.520 ± 0.063 | 0.477 ± 0.044 |
| SVM, RBF kernel | 0.833 ± 0.076 | 0.518 ± 0.083 |
| MLP, matched size | 0.579 ± 0.068 | 0.478 ± 0.059 |
| Quantum kernel SVM, ZZ encoding | 1.000 ± 0.000 | 1.000 ± 0.000 |
| VQC, ZZ encoding | 0.998 ± 0.006 | 0.897 ± 0.050 |

- D2's labels were generated by the same kind of circuit as the ZZ encoding, so this dataset is built to favour quantum models. We use it as a control that shows an advantage is possible when the encoding matches the data.
- The gap widens with one more feature: classical models fall to chance on 3 features while the quantum kernel stays perfect.
- Given much more tuning (a full grid search instead of 10 random trials), the RBF SVM reaches 92% on 2 features but stays at 56% on 3 (`results/check_d2_standardization.csv`).
- With only 20 training samples the quantum models already reach 92% to 96% (`results/learning_curve_d2.csv`).

## H3: the encoding decides, in both directions

Source: `results/gold_encodings.csv`.

Accuracy:

| Encoding | VQC on D1 | Kernel on D1 | VQC on D2 | Kernel on D2 |
| --- | --- | --- | --- | --- |
| Angle | 0.945 ± 0.019 | 0.959 ± 0.016 | 0.567 ± 0.039 | 0.550 ± 0.045 |
| ZZ, input scale 1 | 0.652 ± 0.042 | 0.762 ± 0.053 | 0.998 ± 0.006 | 1.000 ± 0.000 |
| ZZ, tuned input scale (D1 only) | 0.911 ± 0.039 | 0.942 ± 0.012 | not tuned | not tuned |
| Re-uploading | 0.933 ± 0.028 | not applicable | 0.642 ± 0.088 | not applicable |

ROC-AUC on D1: angle VQC 0.989 ± 0.009, kernel 0.994 ± 0.006; ZZ at scale 1, VQC 0.677 ± 0.053, kernel 0.833 ± 0.059; ZZ with tuned scale, VQC 0.966 ± 0.028, kernel 0.984 ± 0.009; re-uploading VQC 0.985 ± 0.009.

Sources: the ZZ scale-1 row on D1 is `results/ablation_scale.csv` (the same 10 candidate settings as the tuned row, with the scale fixed at 1); everything else is `results/gold_encodings.csv`. First version: angle VQC 0.909, ZZ VQC 0.667, ZZ kernel 0.753, re-uploading 0.910 on D1.

- We predicted the encoding would barely matter on D1. At the default input scale it mattered as much as on D2, in the opposite direction. ZZ encoding turns smooth medical features into fast-oscillating ones, so nearby patients no longer look alike.
- Shrinking the inputs before ZZ encoding fixes most of this. With the scale tuned (median 0.11 for the VQC, 0.15 for the kernel), ZZ accuracy rose by 0.26 (VQC) and 0.18 (kernel) over the same candidates at scale 1, in all 15 paired runs, with ROC-AUC up by 0.29 and 0.15. It still stays below angle encoding on D1. This shows the ZZ result depends on the input scale; it is specific to ZZ on this dataset and says nothing about quantum models in general.
- Tuning the scale did not reliably help angle or re-uploading encodings (angle VQC 0.945 vs 0.945, angle kernel 0.959 vs 0.958, re-uploading VQC 0.922 vs 0.941 with the same candidates; `results/scale_all_encodings.csv` vs `results/ablation_scale.csv`). The larger search space only added variance, so those encodings keep scale 1.
- No encoding is best in general. The right one is the one whose built-in pattern matches the data.
- We also found that the ZZ encoding is very sensitive to scaling: stretching D2's angles by a few percent dropped the kernel on 3 features from 100% to 64% (see `docs/design_choices.md`).

## H4: depth, entanglement, gradients and noise

Sources: `results/gold_depth.csv`, `results/gradients.csv`, `results/gold_noise.csv`.

- **Depth:** on D1 with ring entanglement, accuracy was 67.8%, 89.0%, 89.6% and 91.1% at depths 1 to 4. It never fell in the range we tested, so the "then falls" half of the prediction is not supported.
- **Why ring depth 1 fails:** with one layer and a ring of CNOTs, the measured qubit no longer carries its own feature. That feature is the first PCA component, the most informative one.
- **No entanglement:** stuck at 89% at every depth, because the readout then sees only one feature. On D2, entanglement in the trainable layers lifts the VQC from 90% to 100%.
- **Gradients:** with random starting angles, gradient variance falls about 4× for every 2 extra qubits (8.5e-2 at 2 qubits to 4.2e-4 at 10) and hardly changes with depth. The ring of CNOTs spreads the single-qubit readout over all qubits, so even our "local" readout behaves like a global one. Starting from small angles, as our VQC does, keeps gradients 10× larger at 10 qubits (4.1e-3).
- **Noise:** 1,024 shots plus 1% depolarizing and 2% readout error cost at most 0.7 points (VQC on D1: 89.0% to 88.3%). These circuits are shallow, so this says little about deeper ones.

## H5: a classical model can copy the VQC

Sources: `results/gold_fourier_copy.csv`, `results/gold_fourier_accuracy.csv`, `results/gold_fourier_scaled.csv`. Derivation in `docs/fourier.md`.

| Setting | Classical terms needed | Copy quality on unseen data (R²) |
| --- | --- | --- |
| D1, angle encoding, 4 qubits | 81 | 1.0000 |
| D1, re-uploading × 2 | 625 | 0.9998 |
| D1, re-uploading × 3 | 2,401 | 0.9956 |
| D2, angle or re-uploading, 2 qubits | 9 to 49 | 1.0000 |

- With angle encoding, the VQC's output is exactly a weighted sum of 81 sine-and-cosine terms. A linear model on those terms reproduces the trained circuit.
- Trained directly on the labels, the same classical model matches or exceeds the VQC. We report two comparisons on D1, on the same seeds and folds with the same 10-trial budget tuned on training data only:

| D1, accuracy (ROC-AUC) | Fourier model | VQC | Paired difference, Fourier − VQC (better / tie / worse of 15) |
| --- | --- | --- | --- |
| **1. Both at input scale 1**: angle | 0.960 ± 0.017 (0.993 ± 0.006) | 0.945 ± 0.019 (0.989 ± 0.009) | +0.015 ± 0.022 (10 / 3 / 2) |
| **1. Both at input scale 1**: re-uploading | 0.954 ± 0.015 (0.991 ± 0.006) | 0.933 ± 0.028 (0.985 ± 0.009) | +0.021 ± 0.034 (10 / 2 / 3) |
| **2. Both tune their own scale**: angle | 0.961 ± 0.021 (0.993 ± 0.006) | 0.945 ± 0.018 (0.986 ± 0.009) | +0.015 ± 0.026 (10 / 1 / 4) |
| **2. Both tune their own scale**: re-uploading | 0.963 ± 0.013 (0.993 ± 0.007) | 0.922 ± 0.059 (0.986 ± 0.009) | +0.042 ± 0.059 (13 / 0 / 2) |

- Comparison 1 is the twin test: the Fourier model on [0, π] contains every function the scale-1 VQC can express. The VQC rows are `results/gold_encodings.csv` (a second set of scale-1 draws, `results/ablation_scale.csv`, gives 0.945 and 0.941). Comparison 2 checks that the result is not an artefact of the fixed input range: a VQC on scale·x is a Fourier model on scale·x, so each model tunes its own scale (`results/gold_fourier_scaled.csv` vs `results/scale_all_encodings.csv`). In both, the Fourier model matches or exceeds the VQC; the angle gaps are within one standard deviation. On D2 with re-uploading it reaches 79.3% vs 64.2% (first version: 62.0%). It has the same function family but is far easier to train. These are results on this dataset at these sizes, not a general statement about quantum models.
- This argument does not cover ZZ encoding, which is the one encoding where quantum models beat our classical baselines.

## H6: quantum-native data did not favour the quantum model

Source: `results/stretch_d3.csv`. Mean accuracy by number of copies of each test state:

| Model | 2 | 4 | 16 | 64 | 256 | 1,024 |
| --- | --- | --- | --- | --- | --- | --- |
| QCNN (reads 1 bit per copy) | 0.771 | 0.847 | 0.956 | 0.975 | 0.985 | 0.996 |
| Classical, physics features | 0.842 | 0.890 | 0.957 | 1.000 | 1.000 | 1.000 |
| Classical, raw outcome counts | 0.815 | 0.850 | 0.943 | 0.999 | 0.999 | 1.000 |

- Classical measurement plus logistic regression needed no more copies than the QCNN, even without hand-made physics features.
- On hard cases near the transition (|h − 1| < 0.1), classical reaches 90% at 1,024 copies while the QCNN stays near 59%.
- Why: this phase shows up in simple local quantities (how strongly neighbouring spins agree, how far spins lean sideways) that ordinary measurements capture directly. A classical model reads 8 bits from each copy; our QCNN reads one.
- A quantum advantage on quantum data is expected for properties that cannot be read from simple local measurements. Our task is not one of them.
