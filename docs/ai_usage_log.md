# AI usage log

2026-11-15 correction: Codex investigated the SECOM angle-kernel discrepancy,
verified agreement of the independently computed matrices near machine precision,
and implemented a canonical analytic backend for the two equivalent ideal models.
Regression tests independently check statevectors and overlap circuits, ill-conditioned
rankings, finite-shot routing and checkpoint resumption. Targeted corrected outputs
are stored separately; the report requires their equivalence audit. Long reruns
remain user-executed. This establishes equivalent arithmetic, not robustness of
weak-signal classifiers to arbitrary perturbations.

One row per stage of the work. This table is the source for the "AI tool usage" section of the report.

| Date | Prompt | Who ran it | Tool / model | What it produced | What we changed or rejected |
| --- | --- | --- | --- | --- | --- |
| 2026-11-11 | Planning chat (no file) | [TEAM] | Claude Code | `PROJECT_PLAN.md` and a staged work plan | We replaced our first idea (QBoost as the main project) with the three-dataset comparison; QBoost became a bonus |
| 2026-11-11 | 01 Bronze | [TEAM] | Claude Code | `data.py`, `models_*.py`, `evaluate.py`, `experiments/bronze_d1.py`, tests, README | Python 3.12 instead of 3.11 |
| 2026-11-11 | 02 Silver | [TEAM] | Claude Code | Quantum kernel, matched MLP, equal-budget tuning, learning curves, `docs/design_choices.md` | 10 tuning trials instead of 20; kernel cap removed. Two bugs found by the assistant in its own code and fixed: D2 rescaling, and an MLP baseline that collapsed on some seeds |
| 2026-11-11 | 03 Gold: encodings, depth, noise | [TEAM] | Claude Code | ZZ and re-uploading encodings, entanglement options, noise model, gradient study | Gradient study changed to average over all parameters after a single-parameter probe gave a misleading zero |
| 2026-11-11 | 04 Gold: Fourier | [TEAM] | Claude Code | Fourier-feature model, copy test, `docs/fourier.md` | None |
| 2026-11-11 | 05 Stretch: D3 | [TEAM] | Claude Code | Ising data generator, QCNN, measurement-based classical model | Copy budgets extended down to 2 and 4 |
| 2026-11-11 | 06 Bonus: QBoost | [TEAM] | Claude Code | `qboost.py`, `docs/qboost.md` | None |
| 2026-11-11 | 07 Figures | [TEAM] | Claude Code | `make_figures.py`, `figures/`, `notebook.ipynb` | Layout fixed after viewing the rendered figures |
| 2026-11-11 | 08 Report | [TEAM] | Claude Code | `report/report.md` (draft) | [TEAM: record your edits] |
| 2026-11-11 | 09 Slides | [TEAM] | Claude Code | Slide deck and `slides/speaker_notes.md` (draft) | [TEAM: record your edits] |
| 2026-11-11 | 10 Q&A | [TEAM] | Claude Code | `docs/qa_cheatsheet.md` (draft answers only; the live rehearsal is still to do) | [TEAM: record your edits] |
| 2026-11-14 | Implement practical applications and strengthen the competition entry | [TEAM] | Codex | Application loaders, calibration policies, average-precision tuning, industrial holdouts, full-feature baselines, implicit Fourier and density references, D2 duplicate/data-seed audit, simulated quantum verification, resource estimates, paired case uncertainty, tests, figures and generated PDF report/slides | Corrected overstatements about computational quantum advantage and Fourier feature-space growth; preserved original experiment CSVs; no invented team attribution or competition guarantees |
| 2026-11-15 | Implement the agreed PCA8 and angle-encoded Fashion-MNIST QCNN experiment | [TEAM] | Codex | Verified-data loader, 45-parameter QCNN, 44-parameter CNN, matched MLP, strong SVM/logistic controls, nested total-label budgets, validation-only tuning, resumable provenance, learning curves, conditional paired intervals and regression tests | Used the paper's predefined classes 0/1; documented adaptation rather than exact replication, corrected test-dependent scaling and optimizer resets in inspected author code; no real-data training or quantum-win claim; long runs remain user-executed |
| 2026-11-15 | Extend CNN/QCNN comparison from three to ten training runs | [TEAM] | Codex | Separate repeat runner reuses verified pilot checkpoints, adds seeds 3-9 under unchanged training code, retains all classical controls, and reports paired runs and variability | Original poor runs are retained; extra seeds vary image selection as well as initialization; expanded results remain exploratory; additional training is user-executed |
