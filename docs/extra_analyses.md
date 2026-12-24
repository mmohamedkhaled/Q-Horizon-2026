# Extra analyses: results against the pre-registration

Methods and predictions are in [`preregistration_extra.md`](preregistration_extra.md).
They were committed before any of these analyses ran; one amendment was made after a
smoke test and before the full run. Every prediction is listed below with its verdict,
including the ones that failed. The original study's results are unchanged.

| Prediction | Verdict |
| --- | --- |
| P1a. D1 angle kernel: a classical near-copy exists and the quantum kernel is not simpler | **Half right**: near-copy yes (g = 1.24), but the quantum kernel *is* simpler |
| P1b. D2 ZZ kernel: far from classical and much simpler for these labels | **Supported** |
| P1c. D1 ZZ kernel at scale 1: far from classical but more complex | **Not supported**: far, but not more complex |
| P1d. Density-feature kernel equals the ZZ kernel (g ≤ 1) | **Supported** (g = 1.000) |
| P2a. ZZ kernel concentrates at least 2× per qubit; most values below shot noise at 10 qubits | **Supported** |
| P2b. Angle kernel concentrates, more slowly than ZZ | **Half right**: only on uniform inputs, not on D1 |
| P2c. Scale 0.25 largely prevents concentration | **Not supported** |
| P2d. RBF reference does not concentrate (< 3× change) | **Half right**: D1 yes (2.3×), uniform no (5.7×) |
| P3a. On D1 no quantum model is significantly better than a classical one | **Supported** |
| P3b. On D2 the ZZ kernel is significantly better than every classical baseline | **Not supported, narrowly**: against RBF at 2 features, Holm p = 0.051 |
| P3c. Fourier model vs VQC is not significant | **Supported** |
| P3d. On D1 the VQC is significantly worse than at least one classical model | **Not supported** |
| P4a. D2 ZZ kernel ≥ 95% up to p2 = 0.01, and falls at 0.03 | **Half right**: 100% at every level, including 0.03 |
| P4b. D1 angle kernel within 1 point of exact at every level | **Supported** (largest drop 0.7 points) |
| P4c. D1 angle VQC within 2 points of exact up to p2 = 0.01 | **Supported** (−0.9 points; −2.6 at 0.03) |
| P4d. Compiling: no extra two-qubit gates for the D1 kernel or D2; at least 3 more for the D1 VQC ring | **Supported** (D1 VQC: 8 → 22) |

## A1. Geometric difference: could the quantum kernel win at all?

Source: `results/kernel_geometry/geometric_difference.csv`, from
`python -m experiments.kernel_geometry`, which takes about 3 minutes. The headline uses
λ = 0.01; λ = 0.001 and 0.1 lead to the same conclusions.

We use the test of Huang et al. (2021). g measures how far a quantum kernel is from
the closest classical kernel that fits the training labels about as well. If g is
small, a classical kernel can predict as well for *any* labels. If g is large, an
advantage is possible but not certain: it also needs the labels to be much simpler for
the quantum kernel. The model complexity s/N measures that; smaller is simpler.

| Data | Quantum kernel | g (closest classical) | g (fixed RBF) | s_Q/N | best s_C/N | s_C / s_Q |
| --- | --- | --- | --- | --- | --- | --- |
| D1, 4 features (N = 569) | angle, scale 1 | 1.24 | 2.01 | 0.39 | 0.79 | 2.0 |
| | ZZ, scale 1 | 7.51 | 10.23 | 0.71 | 0.79 | 1.1 |
| | ZZ, scale 0.1 | 2.39 | 2.39 | 1.13 | 0.79 | 0.7 |
| D2, 2 features (N = 300) | ZZ | 6.76 | 17.79 | 0.04 | 0.71 | 16.4 |
| D2, 3 features (N = 300) | ZZ | 5.60 | 9.24 | 0.12 | 0.93 | 8.0 |

**What this shows**
- **The two tests agree with our accuracy results before any model is trained.**
  - On D1 the angle kernel has a classical near-copy (g = 1.24). This fits the
    Fourier argument that the angle kernel is a smooth classical kernel, and explains
    why it ties the RBF SVM.
  - On D2 the ZZ kernel is 5 to 7 times further from every classical kernel that fits
    the labels, and a classical kernel needs 8 to 16 times the complexity to fit them.
    That is the profile in which an advantage over RBF is possible, and it is where we
    observed one.
- **A large g alone is not enough.** On D1 the ZZ kernel at scale 1 is also far from
  classical (g = 7.5), yet it is the worst model there (76%). The labels are not simpler
  for it (s_C/s_Q = 1.1). This shows why both conditions are needed. We predicted the ZZ
  kernel would be clearly *more* complex; it is about equal, so the complexity measure
  does not by itself explain its low accuracy (P1c failed).
- **Being far from classical kernels is not quantum hardness.** The explicit
  density-feature kernel reproduces the D2 ZZ kernel exactly (g = 1.000), so D2 is
  matched by a classical model that simulates the circuit. That is possible only because
  the circuit has 2 to 3 qubits.
- **A method lesson.** Our first selection rule (the smallest g over all classical
  kernels) picked an almost-constant kernel that cannot fit the labels. The amendment
  only allows opponents that fit the labels. Without it the test would wrongly say that
  every quantum kernel has a close classical copy.

## A2. Kernel concentration as qubits are added

Source: `results/kernel_geometry/concentration.csv`. Inputs: 200 D1 rows reduced to n
features by PCA, or 200 points drawn uniformly from [0, π]^n.

| Kernel | Inputs | Off-diagonal variance, 2 → 10 qubits | Share below shot noise at 10 qubits |
| --- | --- | --- | --- |
| ZZ, scale 1 | D1 | 7.7e-2 → 6.2e-6 (about 3× per qubit) | 100% |
| ZZ, scale 0.25 | D1 | 9.7e-2 → 3.2e-4 | 92% |
| ZZ, scale 1 | uniform | 5.5e-2 → 2.7e-6 | 100% |
| Angle, scale 1 | D1 | 3.7e-2 → 4.6e-2 (no decay) | 2% |
| Angle, scale 1 | uniform | 8.7e-2 → 3.0e-3 | 80% |
| RBF (classical) | D1 | 1.1e-1 → 4.7e-2 | 4% |

"Shot noise" is 1/√1024 ≈ 0.031, the standard error of one kernel entry estimated
from 1,024 shots.

**What this shows**
- **The ZZ kernel becomes unusable on hardware fast.**
  - From 5 qubits, most of its entries are smaller than the noise of a 1,024-shot
    estimate. By 10 qubits essentially all of them are.
  - The training-kernel matrix then looks like the identity, and an SVM learns nothing
    from it.
  - This adds a hardware cost to the D2 result: the encoding that wins at 2 to 3 qubits
    could not be read out with this shot budget at 10.
- **Shrinking the inputs does not rescue it at 10 qubits.** At scale 0.25, ZZ still has
  92% of its D1 entries below shot noise (P2c failed). The tuned scales in the main
  study (about 0.1 to 0.15) worked at 4 qubits; at 10 qubits they would need to be
  smaller still, which makes the kernel smoother and closer to a classical one.
- **On real data, the angle kernel does not concentrate.** On D1 its spread stays
  constant as PCA components are added, because the later components vary little across
  patients. On uniform inputs it does concentrate (80% below shot noise at 10 qubits).
  Whether concentration happens therefore depends on the data, not only on the circuit
  (P2b half right).
- **The same pattern appears in the gradient study.** Gradients shrink as qubits are
  added (about 4× per 2 qubits). The VQC route and the kernel route hit the same wall:
  both become harder to train or to read out as the circuit grows.

## A3. Which differences are statistically real?

Source: `results/significance/corrected_tests.csv` and `compute_cost.csv`, from
`python -m experiments.significance`, which takes seconds and reads the frozen CSVs
only.

We used the Nadeau–Bengio corrected resampled t-test on the 15 paired runs, since
cross-validation folds share training data and a plain paired t-test is too
optimistic. Holm correction was applied over all 48 comparisons; **16 are significant**.

| Hypothesis | Comparison (difference in accuracy, corrected 95% CI) | Holm p |
| --- | --- | --- |
| H1 | D1: quantum kernel vs each classical model: −0.2 to +0.4 points; every CI includes 0 | 1.0 |
| H1 | D1: VQC vs each classical model: −1.0 to −2.8 points; every CI includes 0 | ≥ 0.07 raw, 1.0 Holm |
| H2 | D2, 2 features: ZZ kernel vs RBF SVM: +16.7 [+7.5, +25.8], 15 of 15 wins | **0.051** |
| H2 | D2, 2 features: ZZ kernel vs logistic regression and MLP: +42 to +48 | < 0.001 |
| H2 | D2, 3 features: ZZ kernel vs each classical model: +48 to +52 | < 0.001 |
| H3 | D1: ZZ vs angle at scale 1: VQC −29.4, kernel −19.7 | < 0.002 |
| H3 | D1: ZZ vs angle with tuned scale: VQC −3.5, kernel −1.7 | 1.0 |
| H3 | D2: ZZ vs angle: VQC +43.1, kernel +45.0 | < 0.001 |
| H5 | Fourier model vs VQC: +1.5 (angle), +2.1 to +4.2 (re-uploading) | 1.0 |
| H6 | D3, ordinary test folds: QCNN vs best classical at each budget: −7.1 to −0.3 | ≥ 0.086 raw, 1.0 Holm |
| H6 | D3, states near the transition: QCNN vs best classical: −41.4 (exact values) and −9.1 (64 copies) | 0.022 |

**What this shows**
- **"Classical matches or beats quantum" on D1 is a tie, not a loss.** No quantum model
  is significantly better than any classical model. The VQC's 1 to 3 point deficit is
  not significant after correction either, so we should say "ties or trails slightly",
  not "loses" (P3d failed).
- **The D2 win over RBF is clear in direction but borderline as a test.** The ZZ kernel
  wins every one of the 15 paired runs against the RBF SVM at 2 features. The corrected
  test still gives p = 0.0016 raw and 0.051 after Holm, because the RBF SVM's accuracy
  varies a lot across folds (± 7.6 points). At 3 features, and against the other
  baselines, the win is significant. Report it as is; do not round it to "significant".
- **The D3 losses are real only near the phase transition.** On ordinary test folds the
  QCNN is never significantly behind; near the transition, classical models are
  significantly better at 64 copies and with exact values.
- **The cost of the quantum models** (`compute_cost.csv`, final fit on D1 with 4
  features; tuning multiplies this by about the number of trials):
  - **VQC:** about 730,000 circuit runs (7.5 × 10⁸ shots) on hardware with
    parameter-shift gradients. In simulation it trains in 5.9 s, against 3 ms for the
    RBF SVM.
  - **Quantum kernel:** about 155,000 circuit runs (1.6 × 10⁸ shots).
  - **Classical models:** none of this, and they are equally accurate.

## A4. Gate-level noise

Source: `results/gate_noise/gate_noise.csv` and `compiled_sizes.csv`, from
`python -m experiments.gate_noise`, which takes about 9 minutes. Seed 0 and 5 folds; the
models and folds are those of `gold_noise`. The exact-mode accuracies match the frozen
`gold_noise` values for seed 0 to four decimals, so the same models were evaluated.

Noise is applied after every gate:
- after each CNOT, depolarizing p2 on each of its qubits (an approximation of
  two-qubit depolarizing);
- after each one-qubit gate, p2/10;
- 1% readout flips;
- then 1,024 shots.

Today's better superconducting devices have two-qubit error rates of roughly 0.001 to 0.01.

| Model | Exact | p2 = 0 | 0.001 | 0.003 | 0.01 | 0.03 |
| --- | --- | --- | --- | --- | --- | --- |
| D1 angle kernel | 96.1 | 95.8 | 95.8 | 95.4 | 95.6 | 96.3 |
| D1 angle VQC | 88.8 | 88.8 | 88.8 | 88.6 | 87.9 | 86.1 |
| D2 ZZ kernel | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| D2 ZZ VQC | 100.0 | 99.7 | 99.7 | 99.7 | 99.7 | 99.7 |

Accuracy in %. Models use default hyperparameters, as in `gold_noise`, so the D1 VQC is
below its tuned 94.5%. The p2 = 0 column has readout error and shots only.

| Circuit | Logical CNOTs | CX after compiling for heavy-hex |
| --- | --- | --- |
| D1 angle kernel (4 qubits) | 0 | 0 |
| D1 angle VQC, 2 layers, CNOT ring (4 qubits) | 8 | 22 |
| D2 ZZ kernel, compute–uncompute (2 qubits) | 8 | 6 |
| D2 ZZ VQC, 2 layers (2 qubits) | 6 | 6 |

**What this shows**
- **At these sizes, per-gate noise barely matters.**
  - The D2 result survives every noise level we tried, including p2 = 0.03, which is
    worse than current hardware. We predicted a drop at 0.03 and there was none (P4a
    half right). The D2 classes are far apart in the ZZ kernel, so a uniform shrinking
    of kernel values does not change the SVM's decisions.
  - The D1 angle kernel has no two-qubit gates at all, so only the weak one-qubit and
    readout noise reach it.
- **Compiling is the hidden cost.** A heavy-hex chip has no 4-qubit loops, so the VQC's
  CNOT ring needs SWAPs: 8 logical CNOTs become 22. Gate error grows roughly with the
  gate count, so the compiled circuit at p2 = 0.01 behaves roughly like the logical one
  at 0.03, which cost 2.6 points.
- **Limits.**
  - These are 2- and 4-qubit circuits, simulated with a simple noise model and no
    crosstalk, drift or coherent errors.
  - Training was exact; noisy training was not studied.
  - Combined with A2, the binding constraint at 10 qubits is shot noise from
    concentration, not gate error.
