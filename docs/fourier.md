# Why a laptop can copy our quantum classifier (H5)

## Plain-English summary

Our quantum classifier looks exotic, but with angle encoding its output is just a weighted sum of a fixed list of sine-and-cosine patterns of the inputs: 81 of them for 4 qubits. We built a classical model that uses exactly those 81 patterns. When we fit it to the trained quantum model's outputs, it reproduced them perfectly on data neither had seen (R² = 1.000). So on this kind of encoding the circuit has no hidden extra power: anything it can learn, a small linear model can learn too. Re-uploading the data several times enlarges the list of patterns quickly, and that growth is the only place where a quantum model could eventually outrun a classical copy. At 10 qubits or fewer, the list is still small enough for a laptop.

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

For a single encoding per feature, the classical copy stays cheap at every size the competition allows. Writing out every feature becomes impractical around 8 to 10 qubits with re-uploading. Sampling-based classical methods may still approximate such models, so even then a quantum advantage is not guaranteed.

## Results

From `results/gold_fourier_copy.csv` and `results/gold_fourier_accuracy.csv` (5-fold × 3 seeds).

**Copy test.** We trained a VQC, fitted a linear model on the Fourier terms to the VQC's outputs on the training fold, and compared the two on the test fold.

| Setting | Terms | R² on unseen data | Same predicted class |
| --- | --- | --- | --- |
| D1, angle, 2 layers | 81 | 1.0000 | 100% |
| D1, re-upload × 2 | 625 | 0.9998 | 99.9% |
| D1, re-upload × 3 | 2,401 | 0.9956 | 99.3% |
| D2, angle, 2 layers | 9 | 1.0000 | 100% |
| D2, re-upload × 2 | 25 | 1.0000 | 100% |
| D2, re-upload × 3 | 49 | 1.0000 | 100% |

The copy is exact wherever there are more training samples than terms. For D1 with three re-uploads there are 2,401 terms and only 455 training samples, so the fit is slightly underdetermined and R² drops to 0.996.

**Accuracy.** Trained directly on the labels with the same tuning budget, the classical Fourier model beats the VQC it mirrors:

| Dataset | VQC | Fourier model |
| --- | --- | --- |
| D1, angle | 0.909 ± 0.049 | 0.960 ± 0.017 |
| D1, re-upload | 0.910 ± 0.032 | 0.954 ± 0.015 |
| D2, angle | 0.554 ± 0.051 | 0.549 ± 0.053 |
| D2, re-upload | 0.620 ± 0.079 | 0.793 ± 0.058 |

Both models draw from the same family of functions. The classical one can set every coefficient freely and its training problem has a single best solution. The VQC must reach its coefficients through 17 to 25 rotation angles, on a bumpy loss surface, so it finds a worse member of the same family.
