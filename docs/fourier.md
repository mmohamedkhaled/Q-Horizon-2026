# Why a laptop can copy our quantum classifier (H5)

## Plain-English summary

With angle encoding the circuit's output lies in a fixed span of sine-and-cosine patterns: 81 for 4 qubits. A classical fit on those patterns reproduced the trained circuit on held-out data (R² = 1.000). The circuit constrains the coefficients, while the classical linear model sets them freely. Re-uploading enlarges the explicit basis, but an implicit kernel accesses that basis without expanding it. Basis size alone therefore gives no computational quantum advantage.

## Derivation for our circuits

**Setup.** A circuit with n qubits receives features x₁…x_d (d = n). Feature i enters only through rotations RY(xᵢ) = exp(−i xᵢ Y/2). Everything else in the circuit (trainable RY and RZ gates, CNOTs) does not depend on x. The output is f(x) = ⟨0| U(x)† Z₀ U(x) |0⟩.

**One encoding per feature (angle encoding).** The generator Y/2 has eigenvalues ±½. Write RY(xᵢ) = Σ_λ e^{−iλxᵢ} P_λ with λ ∈ {+½, −½}. In f(x), each RY(xᵢ) appears once in U and once in U†. Each term in the expansion therefore carries a phase e^{i(λ′ − λ)xᵢ} with λ′ − λ ∈ {−1, 0, +1}. Multiplying over the d features:

```latex
f(x) = \sum_{k \in \{-1,0,1\}^d} c_k \, e^{i\, k \cdot x}
```

f is real, so this equals a real linear combination of the 3^d functions ∏ᵢ gᵢ(xᵢ) with gᵢ ∈ {1, cos xᵢ, sin xᵢ}. The trainable gates change only the coefficients c_k, never the list of functions. `models_classical.fourier_features(X, max_freq=1)` builds exactly this list.

**Re-uploading L times.** Each feature now passes through L rotations in U and L in U†, so the frequency per feature becomes a sum of L differences: k ∈ {−L, …, L}. The real basis is ∏ᵢ {1, cos(kxᵢ), sin(kxᵢ) : k = 1..L}, with (2L+1)^d functions (`max_freq = L`).

**ZZ encoding.** The pair phases 2(π − xᵢ)(π − xⱼ) are quadratic in x, so the output is not a finite Fourier series in x and this argument does not apply. That's consistent with ZZ being the encoding where a quantum model beats our classical baselines on D2.

The circuit has far fewer trainable parameters (17 for 4 qubits, 2 layers) than basis functions (81), so it can only reach a subset of the classical model's function space. The classical Fourier model is therefore at least as expressive as the VQC.

## How many classical features a copy needs

(2L+1)^d columns, for d qubits and L encodings per feature. Memory is for 455 training samples at 8 bytes per value.

| Qubits d | L = 1 | L = 2 | L = 3 |
| --- | --- | --- | --- |
| 2 | 9 | 25 | 49 |
| 4 | 81 | 625 | 2,401 |
| 8 | 6,561 | 390,625 (≈1.4 GB) | 5.8 million (≈21 GB) |
| 10 | 59,049 (≈215 MB) | 9.8 million (≈36 GB) | 282 million |

The table describes **explicit expansion only**, not a lower bound on classical computation. The implicit kernel below avoids this expansion exactly, including the large re-uploading cases.

## Exact implicit kernel (application extension, 2026-11-14)

Let phi_L be the tensor-product real Fourier basis built by `fourier_features`.
By distributing its inner product and using cos(a)cos(b)+sin(a)sin(b)=cos(a-b),

```latex
phi_L(x)^T phi_L(z) = product_i [1 + sum_{k=1}^L cos(k*(x_i-z_i))].
```

The diagonal is `(L+1)^d`. Dividing by it gives the normalized kernel used by
`fourier_kernel` and `FourierKernelSVC`. Each pair costs O(dL) operations,
independently of `(2L+1)^d`; the dense sample kernel still needs O(N^2) memory.
At L=1, `(1+cos(delta))/2 = cos(delta/2)^2`, so this kernel **exactly equals**
the product-state angle-encoded quantum fidelity kernel.

`python -m experiments.kernel_audit` measures equivalence through 10 qubits and
independently regenerates/deduplicates D2. `classical_density.py` also exposes
D2's ZZ fidelity as a linear inner product of explicit density-matrix features
at 2/3 qubits. These are classical simulation references, not a claim that large
arbitrary quantum circuits are efficient to simulate. See [applications.md](applications.md).

## Results

From `results/gold_fourier_copy.csv` and `results/gold_fourier_accuracy.csv` (5-fold × 3 seeds).

**Copy test.** This uses fixed-configuration MSE VQCs, separately from the improved tuned accuracy comparisons below. We trained a VQC, fitted a linear model on the Fourier terms to the VQC's outputs on the training fold, and compared the two on the test fold.

| Setting | Terms | R² on unseen data | Same predicted class |
| --- | --- | --- | --- |
| D1, angle, 2 layers | 81 | 1.0000 | 100% |
| D1, re-upload × 2 | 625 | 0.9998 | 99.9% |
| D1, re-upload × 3 | 2,401 | 0.9956 | 99.3% |
| D2, angle, 2 layers | 9 | 1.0000 | 100% |
| D2, re-upload × 2 | 25 | 1.0000 | 100% |
| D2, re-upload × 3 | 49 | 1.0000 | 100% |

Copy quality depends on sample count, design-matrix rank and regularization; rounded R-squared values do not establish exact arithmetic equality. Having more samples than terms alone is not a general guarantee. For D1 with three re-uploads there are 2,401 terms and only 455 training samples, so the fit is slightly underdetermined and R² drops to 0.996.

**Accuracy.** Trained directly on the labels with the same tuning budget, the classical Fourier model matches or exceeds the VQC it mirrors on D1 and on D2 with re-uploading; on D2 with angle encoding both are near chance and the VQC is nominally ahead (paired difference −0.018 ± 0.070) (accuracy, mean ± std over 15 runs; both at input scale 1; VQC numbers include the Stage 1 loss and threshold options, first version in brackets):

| Dataset | VQC | Fourier model |
| --- | --- | --- |
| D1, angle | 0.945 ± 0.019 (0.909) | 0.960 ± 0.017 |
| D1, re-upload | 0.933 ± 0.028 (0.910) | 0.954 ± 0.015 |
| D2, angle | 0.567 ± 0.039 (0.554) | 0.549 ± 0.053 |
| D2, re-upload | 0.642 ± 0.088 (0.620) | 0.793 ± 0.058 |

**With a tuned input scale.** A VQC that encodes scale·x computes a Fourier series in scale·x, so its twin is the Fourier model on scale·x. Letting each model tune its own scale (same space, folds and 10 trials; `experiments/gold_fourier_scaled.py`) gives, on D1: angle 0.961 ± 0.021 (Fourier) vs 0.945 ± 0.018 (VQC), ROC-AUC 0.993 vs 0.986; re-uploading 0.963 ± 0.013 vs 0.922 ± 0.059, ROC-AUC 0.993 vs 0.986. The conclusion is the same as at scale 1; the angle gaps are within one standard deviation in both comparisons.

Both models use the same Fourier span, but the VQC reaches a constrained subset of its coefficient space. The classical model sets coefficients freely and uses a convex regularized optimization problem. The VQC trains rotation angles through a nonconvex problem. Different optimization, regularization and loss choices can all contribute to the observed accuracy gap; the experiments do not isolate each cause.
