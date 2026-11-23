# Pre-registration: four extra analyses (23 November 2026)

We wrote this file and committed it **before running any of the analyses below**; the
commit time is the record. The original study's results stay frozen. Each analysis
writes only to its own folder under `results/`, gives the classical side the same
treatment, and is reported whatever it shows.

## A1. Geometric difference between kernels

**Question.** Before training anything, could the quantum kernel beat classical
kernels on our data? Huang et al. (2021, *Nat. Commun.* 12, 2631) give a test.

**Method** (`experiments/kernel_geometry.py`, output `results/kernel_geometry/`).
- Data: D1 with 4 PCA features (the study's preprocessing, fitted on all 569 rows; no
  model is trained); D2 with 2 and 3 features (300 rows, data seed 0).
- Quantum kernels: the angle and ZZ fidelity kernels at input scale 1 (the frozen setup).
  On D1, ZZ is also computed at scale 0.1.
- Classical kernels: RBF at 13 bandwidths, gamma = 10^-3 to 10^1 in steps of a
  third of a decade, plus the linear kernel. On D2, we also include the explicit
  density-feature kernel (`classical_density.py`) as a sanity check.
- Every kernel matrix is normalised to trace N.
- Geometric difference with regularisation λ:
  g(K_C ‖ K_Q) = sqrt(‖ √K_Q √K_C (K_C + λI)^-2 √K_C √K_Q ‖_∞).
  The headline uses λ = 0.01; λ = 0.001 and 0.1 are reported for sensitivity.
  Each quantum kernel is compared with the **closest** classical kernel (the minimum g
  over the classical set). That is the strongest classical opponent.
- Label-aware model complexity: s_K = yᵀ(K+λI)^-1 K (K+λI)^-1 y. We report s_K / N for the
  quantum kernel and for the best classical kernel (the one with the smallest s_K).
  Huang et al.'s rule: an advantage is possible only if g is large (of order √N) **and**
  s_C is much larger than s_Q.

**Predictions.**
- P1a. D1, angle kernel: the RBF family contains a near-copy, so g ≤ 2 and s_Q/N ≥ s_C/N.
  There is no room for an advantage.
- P1b. D2 (2 and 3 features), ZZ kernel: g is at least 3 times larger than on D1/angle,
  and s_C/N ≥ 3·s_Q/N. This is the profile in which an advantage over RBF is possible,
  matching the observed 100% vs 83%/52%.
- P1c. D1, ZZ kernel at scale 1: g is large but s_Q/N > s_C/N. In words, the kernel is
  far from every classical kernel but worse for these labels. This matches its 76%
  accuracy and shows that a large g is not enough.
- P1d. Sanity check: on D2, the density-feature kernel has g ≤ 1 against the ZZ kernel,
  because they are the same matrix.

## A2. Kernel concentration as qubits grow

**Question.** Do quantum-kernel values bunch together as qubits are added, so that
shots can no longer tell inputs apart?

**Method** (same script, output `results/kernel_geometry/concentration.csv`).
- Inputs: D1 reduced by PCA to n = 2, 3, ..., 10 features (the study's preprocessing),
  using 200 rows drawn with seed 0. The same is repeated with inputs drawn uniformly
  from [0, π]^n.
- Kernels: angle and ZZ fidelity at input scale 1 and 0.25. The RBF kernel with sklearn's
  `gamma="scale"` is a classical reference.
- Report the mean and variance of the off-diagonal entries, and the fraction of
  off-diagonal entries below 1/√1024, the noise level of one 1,024-shot estimate.

**Predictions.**
- P2a. At scale 1, the off-diagonal variance of the ZZ kernel falls by at least a factor
  of 2 per added qubit from n = 2 to 10. By n = 10, more than half of its off-diagonal
  entries are below 1/√1024.
- P2b. At scale 1 the angle kernel also concentrates, but more slowly than ZZ.
- P2c. At scale 0.25 both concentrate much less. The value at n = 10 is at least 10 times
  the scale-1 value. Smaller scale is the known remedy (bandwidth); it also makes the
  kernel smoother and so easier to copy classically.
- P2d. The RBF reference does not concentrate: its variance changes by less than a factor
  of 3 across n.

## A3. Corrected significance tests and compute cost

**Question.** Which of the differences in the H1–H6 table are statistically real?

**Method** (`experiments/significance.py`, output `results/significance/`). There is
no new training; this reads the frozen CSVs only.
- Pairs are matched by (seed, fold): 15 runs = 3 seeds × 5 folds. D3 has its own run
  layout and is paired the same way.
- Test: the Nadeau–Bengio corrected resampled t-test (2003). It multiplies the variance by
  (1/J + n_test/n_train) to account for overlapping training sets. J is the number of
  paired runs; n_test/n_train is the fold ratio.
- Holm correction at α = 0.05 over the whole family of comparisons, which is listed
  in the script and fixed before running:
  - H1: on D1 at 4 and 8 features, the quantum kernel and the VQC each against
    logistic regression, RBF SVM and the matched MLP;
  - H2: the same on D2 at 2 and 3 features, using the ZZ models;
  - H3: ZZ against angle for the VQC and the kernel, on D1 and on D2;
  - H5: the Fourier model against the VQC, at scale 1 and with tuned scale;
  - H6: on D3, the QCNN against the best classical model at each copy budget, on the
    cv_fold and critical test sets.
- The output reports the mean paired difference, the corrected 95% CI, the raw and Holm
  p-values, and the win count.
- Compute: the mean parameter count, tuning, training and inference time, and the
  estimated hardware circuit executions (formulas in the script), per model and dataset.

**Predictions.**
- P3a. On D1, no quantum model is significantly **better** than any classical model.
- P3b. On D2, the ZZ kernel is significantly better than every classical baseline at both
  feature counts.
- P3c. The Fourier vs VQC difference (H5) is not significant after correction.
- P3d. On D1, the VQC is significantly worse than at least one classical model, but the
  quantum kernel is not.

## A4. Gate-level noise on the evaluated models

**Question.** Does the D2 result survive realistic per-gate errors, and what would
compiling for real hardware add?

**Method** (`experiments/gate_noise.py`, output `results/gate_noise/`).
- Models and protocol: the same as `gold_noise`. These are the VQC and quantum kernel,
  with default hyperparameters, angle encoding on D1 (4 features) and ZZ on D2
  (2 features). Each model is trained exact once per fold. Seed 0 only (5 folds); this
  cut keeps the density-matrix run short and is a disclosed reduction from gold_noise's
  3 seeds.
- Noise model: after every two-qubit gate (CNOT), depolarizing with p2 on each of its
  qubits. After every one-qubit gate, depolarizing with p1 = p2/10. Readout bit flips
  with 1%. Then 1,024 shots.
  - The p2 values are 0, 0.001, 0.003, 0.01 and 0.03; p2 = 0 means readout and shots only.
  - Applying single-qubit depolarizing to each qubit of a CNOT approximates two-qubit
    depolarizing; we say so in the write-up.
- Compilation: each circuit is transpiled with Qiskit for a heavy-hex coupling map, with
  basis {cx, rz, sx, x}, optimisation level 1 and seed 0. We report the two-qubit gate
  count and depth before and after compilation.

**Predictions.**
- P4a. D2 ZZ kernel: mean accuracy ≥ 95% up to p2 = 0.01, and it falls at p2 = 0.03.
- P4b. D1 angle kernel: within 1 point of exact at every p2, because its circuit has no
  two-qubit gates.
- P4c. D1 angle VQC: within 2 points of exact up to p2 = 0.01.
- P4d. Compiling leaves the D1 angle kernel at 0 two-qubit gates and the D2 2-qubit ZZ
  circuits at no more than their logical count. The 4-qubit CNOT ring of the D1 VQC needs
  routing on heavy-hex, which has no 4-cycles, so its count rises by at least 3 (one SWAP).

## Amendment 1 (23 November 2026, before any full run)

The `--quick` smoke test of A1, run on 120 rows of D1 and 100 of D2 and producing no
reported numbers, showed that two of the selection rules above pick degenerate kernels.
The minimum g and the minimum s_C were both reached by an almost-constant RBF matrix
(γ = 10⁻³). Regularisation suppresses nearly all of its directions, so it looks "close"
and "simple" but cannot fit the labels. Huang et al.'s bound has a training-error term
that those rules ignored. We changed the rules before the full run:

- A classical kernel is an **eligible opponent** only if its kernel-ridge fit at the same
  λ has training mean squared error no larger than the quantum kernel's plus 0.05. The
  training MSE is λ²‖(K+λI)⁻¹y‖²/N. The headline g_min and best s_C are taken over
  eligible kernels only.
- We also report one **fixed** opponent with no selection: the RBF kernel with sklearn's
  `gamma="scale"`, which is 1/(n_features · Var(X)).
- The training MSE of every kernel is saved, so readers can apply other rules.

Methods, data and predictions are otherwise unchanged.
