# From accuracy to useful decisions

This extension was implemented on 2026-11-14. It preserves the original D1/D2/D3
experiments and their CSVs. The new protocols and outputs are separate; they
are not retroactively presented as part of the original hypotheses.

## Run and reproduce

```powershell
python -m pytest -q
python -m experiments.applications --dataset all --download-only
python -m experiments.applications --dataset clinical --quick --offline
python -m experiments.applications --dataset secom --quick --offline
python -m experiments.applications --dataset scania --quick --offline
python -m experiments.applications --dataset all --offline
python -m experiments.kernel_audit
python -m experiments.quantum_verification
python make_application_report.py
```

Full application runs use 10 trials, three seeds, and one CPU thread per process.
Clinical data use five stratified folds. The industrial applications use fixed
holdouts and repeat training with three seeds; these are **not** three independent
test populations. `--quick` uses very small training cohorts and reduced epochs
and writes only to `results/tmp/`. Its scores are smoke tests, not report results.

`--resume` reuses completed per-model checkpoints only when source code, data,
versions and configuration match the saved manifest. It does not silently mix
results from different runs. Source archives live in ignored `.data/` and are
SHA-256 verified on every load. Run `--download-only` once for offline use.

## Three public-data applications

| Application | Positive label | Test design | Primary decision |
| --- | --- | --- | --- |
| Pathology review | Malignant breast-mass sample | Stratified 5-fold x 3 seeds | Highest calibration threshold achieving at least 95% empirical recall |
| Manufacturing inspection | Failed SECOM line test | Earliest 75% of timestamps train; later 25% test | Rank each test batch; inspect at most 10% |
| Truck diagnosis | APS-related fault, versus another fault | Original 60,000 training / 16,000 test records | Minimize calibration cost: 10 FP + 500 FN |

The pathology task uses **features from needle-aspirate images**, rather than
screening images or ordinary patient medical histories. Its 95% target is an
illustrative experimental policy and is not guaranteed on the test population.
There is no external clinical validation.

SECOM contains 1,567 production records and 104 failures. The actual archive has
590 measurement columns, although the UCI summary lists 591 features. Missing
values and constant columns are handled inside the fitted training pipeline.
Timestamps determine the outer holdout and are never model inputs. The sensors
are anonymized, so the study makes no causal explanation or advance-warning claim.

Scania concerns fault-source diagnosis and workshop routing, **not forecasting
when a future breakdown will occur**. The costs are benchmark units, not an
estimate in dollars. The negative class contains other component faults, not
necessarily healthy trucks. The official test population keeps its original
class prevalence. Matched comparisons cap the outer training cohort at 2,400
stratified rows to make repeated kernel experiments practical; all-feature
deployment references use all 60,000 training rows. Every model reserves 20% of
its outer training cohort for calibration before tuning or fitting.

## Leakage controls and model comparisons

1. Form the outer train/test split. When chronological, preserve time order for
   the calibration split and the inner tuning split too.
2. Reserve calibration rows; they never train the model or its preprocessor.
3. Tune hyperparameters by **average precision**, on an inner validation split
   of the remaining fitting rows, with 10 random trials per model.
4. Refit the selected model on the fitting rows only. The pipeline learns median
   imputation, constant-column removal, scaling and (where used) PCA/angle scaling.
5. Select the decision threshold using calibration scores. Freeze model and
   threshold. There is no post-calibration refit.
6. Score clean and stressed test data. Missingness and noise perturbations use
   fitting-row statistics and deterministic model-independent seeds. They are
   illustrative stress tests, not measurements of deployment drift.

The matched roster uses four PCA components for logistic regression, RBF SVM,
boosting, a small MLP, VQC, quantum kernel, and two implicit Fourier kernels.
The MLP has 19 parameters; the VQC has 9, 17 or 25, depending on tuned depth.
Parameter matching is an approximate control, not a universal fairness criterion.
All-feature logistic and boosting models are reported separately as deployment
references. Equal trial counts do not imply equal optimization difficulty or
compute cost; timings and hardware-work estimates are recorded separately.

Capacity policies use a stable ranking of the **incoming unlabeled batch** and
select `floor(capacity * batch_size)` cases, so they never exceed the budget.
Tied scores are broken by original batch order, without looking at labels.
Threshold policies keep equal scores together. Cost selection includes the
possibilities of inspecting nobody and inspecting everybody.

Metrics include average precision (the particular PR summary used here),
ROC-AUC, recall, precision, specificity, balanced accuracy, F1, confusion counts,
inspection rate and per-case cost. Unit FP/FN costs outside Scania are error
counts only and have no claimed economic interpretation.

The generated report pools operational counts across folds within each seed,
then averages seed-level metrics. This weights patients/cases correctly when
folds contain slightly different positive counts. Average precision remains a
mean of fold scores because margins from separately fitted models are not
cross-calibrated. Raw `summary.csv` retains conventional fold mean/std values.

## Uncertainty and resource accounting

`application_analysis.py` compares models on the same held-out cases. It averages
repeated-seed outcomes within each case, then uses 2,000 paired bootstrap draws.
Clinical and Scania comparisons stratify cases by class. SECOM resamples circular
blocks of 20 chronological cases to allow local temporal dependence; this block
size is a declared analysis choice rather than an estimated dependence horizon.
This prevents repeated predictions being counted as independent patients or
trucks. Intervals condition on fitted models and the observed test population.
They do not capture all model-selection, retraining, long-range dependence or
population-shift uncertainty. An interval that includes zero means that no
reliable difference was established, not that the true difference is zero. A held-out population and a prospective study
remain different things.

`resources.py` estimates naive hardware workload for the **final fit and one
test batch**, excluding tuning, calibration, queue/reset time and compilation.
VQC parameter-shift estimates count two shifted circuits per rotation plus
one forward pass per example per epoch. Bias gradients are classical. Quantum
kernels reuse symmetry and known noiseless diagonal values: m(m-1)/2 training
overlaps and m overlaps per test case. Shot estimates assume 1,024 shots per
circuit. Gate counts are logical two-qubit operations before device compilation.
These estimates are not measured hardware execution times. Simulator wall times
are sensitive to other processes and should not be read as device latency.

## Why the classical equivalents matter

### Numerical correction (2026-11-15)

On SECOM, independently computed statevector overlaps and analytic Fourier
kernels agreed to roughly 1e-15, but SVM fitting amplified the roundoff enough
to alter near-flat score rankings. Tightening the solver tolerance alone did
not establish convergence in a bounded diagnostic. The apparent performance
gap must not be interpreted as a quantum benefit.

`stable_angle_kernel.py` evaluates the exact identity
`K(x,z) = product_i cos((x_i-z_i)/2)^2` through one canonical arithmetic path
for both ideal angle models. This avoids backend-dependent roundoff and the
cancellation in `(1+cos(delta))/2` near pi. The quantum class explicitly names
this backend `analytic_angle`; it does not claim to execute a quantum computer.
Statevectors and compute-uncompute circuits independently verify the formula
in regression tests. Finite-shot/noisy circuit evaluation stays separate.

Run `python -m experiments.correct_angle_kernels --dataset all` after the current
benchmarks. This retrains only the two kernel SVMs with the original splits,
ten C trials, calibration and policies. It writes separate, resumable files to
`results/kernel_correction` and verifies identical held-out scores and decisions.
The original CSVs, VQCs, boosting and QCNN results are preserved. The report
builder requires this audit and overlays the corrected pair for its figures
and tables; it refuses stale or incomplete corrections. `run_remaining.py`
now includes this step automatically. An already-running copy of that script
may require the correction command and report command afterward.

Each manifest fingerprints the code that produced it, and the report builder
refuses results whose code has changed. Later quantum-model work
(`feature/quantum-model-improvements`) changed `models_quantum.py` but kept the
defaults these benchmarks use. `python -m experiments.audit_application_code`
recovers the recorded sources from git, checks that they hash exactly to the
manifests' fingerprint and that only `models_quantum.py` changed, then fits the
recorded and current `VQCClassifier` and `QuantumKernelSVC` on the same inputs
with the benchmarks' own search spaces (40 checks) and requires bit-identical
scores, decisions and fitted parameters. It writes
`results/applications/code_equivalence.json`. The report builder accepts that
record only while the current code and the audit script still hash to the
audited values; any further change requires a new audit or a rerun. The
angle-kernel correction's own fingerprint does not cover `models_quantum.py`;
its `AnalyticAngleQuantumKernelSVC` inherits the new `scale` parameter only at
its default of 1, which leaves its outputs unchanged.

Why the audit's inputs suffice for all three applications: with the defaults the
benchmarks use, every changed line reduces to an IEEE-754 identity that holds for
any finite input (multiplying by 1.0 for the scale, the sample weights and the
output scale; subtracting a threshold of 0.0), in the forward pass and in the
gradients; the new argument checks only reject non-default values. The
benchmarks also score in exact mode only. So equivalence does not depend on
which dataset supplies the inputs; the 40 empirical checks (real clinical rows
and random angles including the range edges) confirm the identities in practice.
Limits: SECOM and Scania rows were not themselves run through the audit (their
archives were not downloaded), and the audit covers the two model classes the
benchmarks build, not the QCNN, whose code did not change.

This fix establishes representation equivalence; it does not guarantee that
weak-signal rankings are robust to data perturbations or generalize well.

The implicit Fourier kernel computes the entire tensor basis inner product in
O(dL) per pair. It avoids exponential feature expansion, although a full kernel
matrix still costs O(N^2) memory. At L=1 it exactly matches the angle-encoded
quantum fidelity kernel. Floating-point SVM solvers can give slightly different
rankings among nearly tied scores, despite mathematically identical kernels.

`experiments.kernel_audit` also regenerates D2 with data seeds 0, 11 and 23,
removes exact duplicate feature rows **before** cross-validation, and includes
an explicit classical density-feature SVM. At 2/3 qubits the density matrices
have only 16/64 complex entries. Their real and imaginary components give an
ordinary linear feature representation whose inner product is the fidelity.
This reference explicitly simulates the feature map classically; it is feasible
at these sizes and makes no asymptotic simulation claim. D2's result concerns
useful feature geometry, not demonstrated computational quantum advantage.

## Simulated quantum laboratory application

`experiments.quantum_verification` extends D3 into phase-acceptance testing under
coherent local RY control drift (0.05 and 0.20 radians). It compares QCNN with
classifiers trained on local Z/X measurements or bitstring histograms at equal
**test-state** copy budgets (4, 16, 64 and 256). A near-crossover set remains
held out. Unitary drift preserves normalization; measurement sampling accounts
for finite copies. The data are simulated, and h<1/h>1 labels for an eight-spin
system describe a finite-chain crossover convention.

QCNN training uses exact expectations; classical training uses repeated sampled
features. No total-training-copy advantage is claimed. QCNN training workload
is left unknown rather than reported as zero. Experimental related work has
demonstrated QCNN phase recognition on seven superconducting qubits, but that
result is not evidence of hardware advantage for this implementation.

## Artifacts and submission

For a local inference demonstration, train a bundle without touching the holdout:

```powershell
python application_cli.py train --dataset secom --model boost_full --offline
python application_cli.py predict --bundle artifacts/secom/boost_full --input artifacts/secom/boost_full/heldout_example.csv --policy capacity10 --output artifacts/secom/boost_full/decisions.csv
```

The bundle includes a fitted pipeline, frozen calibration thresholds, a checksum,
an input-column template and a small held-out example. CSV columns must follow
the original measurement order using the generated `feature_000` names; an
optional `case_id` is preserved. Labels and timestamps are rejected as inputs.
The output contains ranking scores and review decisions, not probabilities.
`application_demo.ipynb` replays the same workflow from saved benchmark predictions.
Bundles are local Python pickle files: load only ones you produced and trust.

- `results/applications/<name>/manifest.json`: source, checksums, versions and protocol.
- `results/applications/<name>/models/`: individual model metrics and compressed
  held-out predictions, including the decision under each policy.
- `results/applications/<name>/metrics.csv`, `summary.csv`, `capture_curves.csv`.
- `results/applications/<name>/baselines.csv`: fixed review-nobody and
  review-everybody controls, including prevalence and benchmark costs.
- `results/applications/paired_comparisons.csv`: conditional uncertainty estimates.
- `results/kernel_audit/`: classical-equivalence and independent D2 data-seed audit.
- `results/quantum_verification/`: simulated laboratory verification results.
- `report/application_results.md`: generated results and uncertainty tables.
- `report/application_appendix.pdf`: generated four-page application appendix.
- `slides/application_slides.pdf` and `slides/application_speaker_notes.md`: generated
  application-only slides.

These cover the application extension only. The competition deliverables,
`report/submission.pdf` and `slides/presentation.pdf`, cover the whole study and are
built by `python build_submission.py` (see the README).

Copy `submission_metadata.example.json` to `submission_metadata.json` and fill in
the registered team name, actual member contributions and repository URL before
rebuilding the PDFs (both builders read it). Missing attribution is displayed explicitly; no names or
contributions are invented. Human verification and rehearsal are still necessary.

## Primary sources

- [Breast Cancer Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- [SECOM](https://archive.ics.uci.edu/dataset/179/secom), McCann and Johnston, DOI 10.24432/C54305.
- [APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks).
- [Schuld, Sweke and Meyer: data encoding and Fourier expressivity](https://doi.org/10.1103/PhysRevA.103.032430).
- [Schuld: supervised quantum models as kernel methods](https://arxiv.org/abs/2101.11020).
- [Huang et al.: Power of data in quantum machine learning](https://doi.org/10.1038/s41467-021-22539-9).
- [Cong, Choi and Lukin: Quantum convolutional neural networks](https://arxiv.org/abs/1810.03787).
- [Herrmann et al.: experimental QCNN phase recognition](https://arxiv.org/abs/2109.05909).
