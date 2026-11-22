# Application extension slides: speaker notes

Generated from the same completed experiments as application_slides.pdf. These cover the application extension only; the competition talk is slides/presentation.pdf with slides/speaker_notes.md.

## 1. When does a quantum classifier earn its keep? (30 seconds)

Three practical decisions: pathology review, manufacturing inspection, truck diagnosis.
We compare decision quality, classical equivalents, and estimated hardware work.

## 2. The operational question (40 seconds)

Pathology: a 95% recall target chosen on calibration data.
Manufacturing: inspect at most 10% of each batch.
Truck diagnosis: minimize 10 x unnecessary checks + 500 x missed APS faults.

## 3. A comparison we can defend (40 seconds)

Training, calibration and test remain separate. Every model gets 10 tuning trials.
Shared PCA inputs for controlled comparisons; all-feature classical deployment references.
Chronological manufacturing holdout; official truck holdout; paired case uncertainty.

## 4. Decisions on held-out cases (60 seconds)

Pathology: with a 95% calibration recall target, held-out VQC recall is 95.1% and all-feature boosting recall is 93.6%. The target is not a test guarantee.
Manufacturing: at 10% inspection capacity, VQC detects 11.1% of failures; all-feature boosting detects 9.7% on the chronological holdout.
Truck diagnosis: VQC cost 2645 units per 1,000 cases; all-feature boosting 704. Costs are benchmark units.

## 5. Why the encoding matters (60 seconds)

The simple VQC lies in a Fourier span; a classical model can reproduce its output.
An implicit kernel accesses the full Fourier basis without exponential feature expansion.
At L=1 the classical kernel equals the angle quantum kernel exactly.
On D2, small explicit density features expose the same geometry classically.
D2's exact classical density-feature reference also reaches 100% after deduplication and independent regeneration. The claim is matched feature geometry, not computational quantum advantage.

## 6. Where quantum data enters the workflow (40 seconds)

A simulated phase-verification application, with equal test copies and control drift.
The copy budget is equal at testing only. Training uses exact QCNN expectations and resampled classical measurements. The states are simulated, and an eight-spin system has a crossover rather than a sharp thermodynamic transition.

## 7. What we learned (30 seconds)

Pathology: with a 95% calibration recall target, held-out VQC recall is 95.1% and all-feature boosting recall is 93.6%. The target is not a test guarantee.
Manufacturing: at 10% inspection capacity, VQC detects 11.1% of failures; all-feature boosting detects 9.7% on the chronological holdout.
Truck diagnosis: VQC cost 2645 units per 1,000 cases; all-feature boosting 704. Costs are benchmark units.
No computational quantum advantage is demonstrated at these sizes.
The contribution is a reproducible way to decide when a quantum model is useful.
