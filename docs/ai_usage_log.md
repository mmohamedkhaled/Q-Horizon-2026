# AI usage log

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
