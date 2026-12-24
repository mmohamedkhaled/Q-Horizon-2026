# Design choices

Every quantum design choice, what we picked, and why. Section 3 of the report draws on this file.

## Data preparation

**Choice (D1):** standardize → PCA to n components → rescale each feature to [0, π].
**Why:** each feature becomes the rotation angle of one qubit, so the number of features must equal the number of qubits (4 or 8 here, within the 10-qubit cap). PCA keeps the directions with the most variance. [0, π] is used because RY(0) and RY(π) are opposite states, so the full range of a feature maps onto the full range of a qubit without wrapping around. All preprocessing is fitted inside each training fold, so no test data leaks into training.

**Choice (D2):** features are passed to every model unchanged.
**Why:** D2's features already are angles in [0, 2π), and its labels depend on them through fast-oscillating functions. Our first version rescaled D2 with a per-fold min-max scaler, which stretched the angles by up to 5%. That was enough to drop the ZZ quantum kernel on 3 features from 100% to 64% accuracy. We found the cause, removed the rescaling and re-ran every D2 experiment. This is a finding in itself: these encodings are very sensitive to how the data is scaled.

**Fairness:** classical models receive exactly the same features as quantum models. Because classical models often prefer standardized inputs, `experiments/check_d2_standardization.py` checks whether leaving D2 unscaled held them back. It did not: standardizing changed their accuracy by at most 7 points in either direction and none came close to the quantum models (`results/check_d2_standardization.csv`). The same check gives the RBF SVM a full grid search instead of 10 random trials, which lifts it to 92% on 2 features and leaves it at 56% on 3 features.

## Encoding

**Angle encoding (D1 default):** one RY(xᵢ) per qubit. It is the simplest encoding and uses no entanglement. Each feature enters the circuit once, which limits the model to a sum of first-order sine and cosine terms (see `docs/fourier.md`).
**ZZ / IQP encoding (D2 default):** Hadamards, then phases 2xᵢ, then pair phases 2(π − xᵢ)(π − xⱼ), with the whole block repeated twice (Havlíček et al., 2019). It matches the circuit that generated D2's labels, so it tests whether an encoding that suits the data matters. It entangles qubits through products of features. We checked that it matches qiskit's `ad_hoc_data` generator up to a sign convention, which leaves every kernel value unchanged.

## VQC circuit (ansatz)

**Choice:** L layers, each with a trainable RY and RZ on every qubit, then a ring of CNOTs.
**Why:** RY and RZ together can rotate a qubit to any point on the Bloch sphere. The CNOT ring lets every qubit influence the measured qubit after a few layers. This is a standard "hardware-efficient" ansatz: shallow and made only of native gates. Parameters: 2·n·L + 1 (including the bias).

## Readout and loss

**Choice:** the expectation ⟨Z₀⟩ ∈ [−1, 1] plus a trainable bias b; predict sign(⟨Z₀⟩ + b); mean squared error against labels in {−1, +1}.
**Why:** a single-qubit measurement is the cheapest readout on hardware, and the bias lets the decision threshold move away from 0, which matters on D1 where 37% of samples are malignant. MSE is smooth and bounded, which keeps gradients well behaved.
**Tuned options (Stage 1):** the VQC's search space also chooses `loss` ("mse", or "logistic": log(1 + exp(−y·a·f)) with a trainable output scale a, since ⟨Z₀⟩ + b alone is bounded), `class_weight` (None or "balanced", scikit-learn's n / (2·n_class) per sample) and `threshold` ("zero", or "train": the cut that maximizes balanced accuracy on the training scores, never on validation or test data). They share the same 10 trials as every other model. The defaults (MSE, no weights, threshold 0) reproduce the original model exactly, which the application benchmarks rely on (`experiments/audit_application_code.py`). Why: the first VQC ranked patients almost as well as the classical models (ROC-AUC 0.984) but lost accuracy to a misplaced cut-off under squared error with unbalanced classes; these options raised it from 0.909 to 0.945 on D1.

## Optimizer

**Choice:** Adam, mini-batches of 32, small random initial angles (σ = 0.1).
**Why:** Adam adapts its step size per parameter and copes with noisy mini-batch gradients. Small initial angles start the circuit near the identity, which helps avoid flat regions of the loss early in training. Gradients are computed by backpropagation through the simulator. On hardware, the parameter-shift rule would give the same gradients using two circuit runs per parameter.

## Quantum kernel

**Choice:** k(x, x′) = |⟨ψ(x)|ψ(x′)⟩|² with an SVM on the precomputed kernel. The `compute_uncompute` method (encode x, then undo the encoding of x′, then read the probability of all zeros) is the hardware recipe. It needs n qubits, against 2n + 1 for a swap test.
**Simulation shortcut:** by default we compute the same number exactly from the N simulated states (`statevector`). A unit test confirms that both methods give identical kernels. Because of this, the 300-sample training cap in the original plan is not needed: the cost is N state simulations, not N² circuits. **This is a deliberate change from `PROJECT_PLAN.md`.**

## Input scale

**Choice:** both quantum models multiply features by `scale` before encoding (x → scale·x, in every encoding and every execution path; default 1). Only the ZZ models on D1 (`vqc_zz`, `qkernel_zz` in `gold_encodings`) tune it, `scale ~ loguniform(0.02, 2.0)`, inside the same 10 trials (spaces `vqc_scale`, `qkernel_scale`). Angle and re-uploading encodings, every D2 model and every other experiment keep scale = 1, except the two that study the scale itself (`ablation_scale`, `gold_fourier_scaled`).
**Why:** D1's features are mapped to [0, π], and that range is our choice, not the data's. The RBF SVM tunes its width through gamma; the quantum models had no comparable knob. With ZZ encoding the pair phases 2(π − s·xᵢ)(π − s·xⱼ) are large at s = 1, and a smaller scale makes the feature map much smoother: on D1 the ZZ models went from about 0.65 to 0.91 (VQC) and 0.76 to 0.94 (kernel). D2's features are themselves the quantum-native angles that generated the labels, so rescaling them would break the structure being tested (see `data.make_preprocessor`).
**Why not angle or re-uploading:** we first tuned the scale for every encoding. A same-candidate ablation (`experiments/ablation_scale.py`) showed no gain for them: angle VQC 0.945 vs 0.945, angle kernel 0.959 vs 0.958, re-uploading VQC 0.922 vs 0.941. The larger search space only added variance: a few folds chose a small scale with threshold "zero", which keeps the ranking (ROC-AUC ≥ 0.97) but misplaces the cut-off. Both runs are kept in `results/scale_all_encodings.csv` and `results/ablation_scale.csv`.
**Caveat:** adding a key to a search space changes every random draw of the other hyperparameters. The ablation fixes `scale` at 1 with the same keys, so both arms see the same 10 candidates and only the scale differs. The gain is specific to ZZ on D1 within this protocol; it is not evidence that quantum models generally benefit, nor that the result generalizes to other data.

## Tuning budget

**Choice:** every model gets the same number of random hyperparameter draws (10 per fold), chosen on a 75/25 split of the training fold only. The search spaces are in `experiments/search_spaces.py`.
**Why:** a fair comparison means equal tuning effort. Ten trials instead of the 20 in the plan keeps the full run under about an hour on a laptop. The budget is the same for every model, so the comparison stays fair.

## Matched MLP

**Choice:** one hidden layer whose width is chosen so the parameter count is close to that of a 2-layer VQC (19 vs 17 at 4 qubits; 31 vs 33 at 8 qubits).
**Why:** it separates "quantum vs classical" from "more parameters vs fewer".

## Circuit variants tested in the Gold tier

**Re-uploading:** the angle encoding is repeated before every trainable layer. With L layers each feature enters L times, which widens the set of functions the circuit can express (see `docs/fourier.md`).
**Entanglement pattern:** `none` (no CNOTs), `linear` (a chain) or `ring` (a chain plus one closing CNOT). Depth and entanglement experiments use fixed hyperparameters (learning rate 0.05, 30 epochs), so only the factor under study changes.

## Shots and noise

**Choice:** models are always trained on the exact simulator, then the same trained model is scored three ways: exact, with 1,024 shots, and with a noise model plus 1,024 shots.
**Noise model:** 1% depolarizing error on every qubit after each circuit block (the encoding and each trainable layer) and a 2% readout bit-flip. These are round numbers of the same order as published error rates for current superconducting devices. They are illustrative and do not model any specific machine. Compilation, measurement budgets and latency on real hardware were not studied. Hardware would not automatically make these classifiers more accurate than their ideal simulation.
**Why train exactly:** it isolates what noise does to a finished model. Training under noise would add a second effect (noisy gradients) that we did not have time to study.

## Gradient study

**Choice:** for 2 to 10 qubits and depths 1 to 4, we draw 200 random inputs and parameter sets and record the variance of the gradient, averaged over all parameters. We compare a local readout ⟨Z₀⟩ with a global one, and fully random starting angles with the small-angle start our VQC uses.
**Why average over parameters:** with a CNOT ring at depth 1, ⟨Z₀⟩ does not depend on qubit 0's own rotations at all, so tracking a single parameter can give a misleading zero.

## D3: quantum-native data

**Dataset:** ground states of an 8-spin transverse-field Ising chain, H = −Σ ZᵢZᵢ₊₁ − h Σ Xᵢ with open ends, found by exact diagonalization. Label: ordered (h < 1) or disordered (h > 1), with balanced classes. States with |h − 1| < 0.1 are held out as a separate "hard cases" test set. With 8 spins the transition is a smooth crossover, so labels near h = 1 are a convention.
**Quantum model (QCNN):** three rounds of a shared 2-qubit block on neighbouring pairs followed by pooling (8 → 4 → 2 → 1 qubits), then one measured qubit; 26 trainable parameters. The state is loaded with `StatePrep`. On real hardware the state would come from a quantum experiment or sensor, and loading a vector is a simulation convenience.
**Classical model:** measures each copy of the state in the Z basis or the X basis (half each) and learns from the outcomes, using either hand-made physics features (mean spins and neighbour correlations) or raw outcome frequencies.
**Equal data access:** both sides get the same number of copies of each test state. The QCNN reads one bit per copy (its single measured qubit); the classical model reads 8 bits per copy. Training copies are treated as unlimited for both: the QCNN trains on exact expectations, and the classical model sees each training state measured four times at the test budget.
**Tuning:** default hyperparameters for every D3 model, so the tuning budget is equal (zero).
