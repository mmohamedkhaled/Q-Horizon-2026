> **Final team update (28 November):** Attribution has been filled for
> **sudo win --prize**: Mohamed Anan, Bavly Peter, Mohamed Khaled and Ziad Eliwa.
> Technical roles follow commit evidence; Ziad is assigned presentation/Q&A.
> See `submission/TEAM.md`. The named PDFs and final ZIP build successfully.
> GitHub rejected the requested public-visibility change because the connected
> account has push permission but no admin permission; the owner must finish it.

# Final preparation handover - 28 November 2026

The latest upstream contributions (`7849b87` and `fb3f4c1`) were pulled and
reviewed. The November 22 handover below remains useful history; follow
[submission/README.md](submission/README.md) for the current finalization path.

Run `python prepare_submission.py --final` after filling the local, Git-ignored
`submission_metadata.json`. It checks identities, retained results, tests and
PDF limits, then creates the upload ZIP. No training is needed. Unknown names
and human contributions are never inferred from commit authors.

The report now distinguishes fixed Fourier copying from tuned classification,
contains the VQC's actual parameter-count caveat, states the extra Scania
training population for full-feature references, and discloses exploratory
model development. The Fashion training-history review is in
`docs/fashion_training_review.md`. The main study conclusion is unchanged.

The PDF brief leaves the submission link unspecified; only the team can supply
any updated organizer instructions. The final build cannot certify attendance,
human understanding, rehearsal, repository access or actual external submission.

---

# Handover

Updated 22 November 2026 for whoever picks this project up next: a teammate, or a new AI
assistant session with no memory of the earlier work. Replaces the 11 November version.

## Where things stand

This is our entry for the Q Horizon 2026 competition. **All experiments are finished and
frozen.** The 4-page report and the slides are built and selected headline numbers in them are checked
against the results. What remains is team input, human review, rehearsal and submitting;
the task list with owners and dates is [TASKS.md](TASKS.md).

- **Deadline:** Saturday 28 November, 23:59 Cairo time. Aim to submit Friday 27 November.
  The 5-minute talk plus 3 minutes of questions is on Monday 30 November.
- **Repository:** https://github.com/mmohamedkhaled/Q-Horizon-2026 (private for now; it is
  meant to become public, see task 12).
- **Working folder:** use the repository root; the final review is in `D:\Projects\QHorizon`.

## The project in five sentences

We ask when a small quantum classifier (10 qubits or fewer, simulated) is worth using
instead of a classical one, under a shared fair protocol. We run the same quantum models
on medical records (D1), circuit-generated data (D2), spin-chain quantum states (D3),
three real decision tasks, and Fashion-MNIST with few labels. Classical models match or
beat the quantum ones everywhere except D2, where the ZZ encoding matches how the labels
were made. Even there, a classical model with the same density features also reaches 100%.
The central explanation is that our trained circuit is a sum of 81 sine waves that a
classical model copies exactly (R² = 1.000) and slightly outperforms (96.0% vs 94.5%).

## The deliverables

| File | What it is | Source |
| --- | --- | --- |
| `report/submission.pdf` | The 4-page competition report | `report/submission.html` |
| `slides/presentation.pdf` | 7 timed slides plus 1 backup | `slides/slides.html` |
| `slides/speaker_notes.md` | Script for each slide, about 4 min 35 s | hand-written |
| Repository | The code and README judges run | this folder |

Rebuild both PDFs with `python build_submission.py`. It:
- fills the team fields from `submission_metadata.json`, and shows highlighted `[TEAM: ...]`
  markers while that file is missing;
- recomputes selected headline numbers from `results/` and refuses to build if one differs;
- prints the pages with headless Chrome or Edge;
- fails if the report is over 4 pages or the slide count is wrong.

Use `--final` for the last build: it also fails while any team field is empty. **Edit the
HTML, never the PDFs.**

The earlier application-only outputs are kept as `report/application_appendix.pdf`,
`slides/application_slides.pdf` and `slides/application_speaker_notes.md`.
`make_application_report.py` writes those names, so it can no longer overwrite the
submission.

## Read these first

| File | What it gives you |
| --- | --- |
| `TASKS.md` | What is left, who owns it, when it is due, and the draft organizer email |
| `README.md` | Overview, results summary, setup and run commands |
| `report/submission.pdf` | The whole story in 4 pages |
| `results/hypotheses.md` | Every prediction, its verdict and the numbers behind it |
| `PROGRESS.md` | The Fashion-MNIST results and what they do and do not show |
| `docs/design_choices.md`, `docs/fourier.md` | Why each modelling choice was made; the main explanation |
| `docs/qa_cheatsheet.md` | 19 likely judge questions with short answers |

## Setting up on a new machine

Requires Python 3.12, and Chrome or Edge for building the PDFs. In PowerShell, from the
repo folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Run the complete test suite; runtime depends on the machine. Any core experiment accepts `--quick` for a
fast smoke test, for example `python -m experiments.silver_d2 --quick`.

## Fresh-clone check (22 November 2026)

We cloned the committed `main` (`7849b87`) into an empty folder, made a new Python 3.12
environment, and installed `requirements.txt` from scratch (86 s). Results:

- **Tests:** all 85 committed tests pass. The 5 new submission tests are not committed yet.
- **Quick modes:** every core experiment's `--quick` run finished without error, and so did
  `experiments.applications --dataset clinical --quick`, which downloads the public WDBC
  archive.
- **Full re-runs compared with the committed CSVs:** we re-ran `bronze_d1`,
  `check_d2_standardization`, `check_vqc_threshold`, `gold_fourier_scaled`,
  `gold_gradients`, `stretch_d3` and `bonus_qboost` in full, and compared every non-timing
  value with the committed CSVs. All were identical except `check_vqc_threshold`, where the
  largest difference is 4e-16 (floating-point rounding). Several older CSVs (`bronze_d1`,
  `stretch_d3`, `bonus_qboost`) were written before `evaluate.py` added extra metric
  columns, so a re-run writes a wider file whose original columns match exactly. **Do not
  commit re-run outputs over the frozen CSVs**: that would only change the format.
- **Figures and notebook:** `make_figures.py` and a full execution of `notebook.ipynb`
  both succeed.
- **Not covered:** the long runs (`silver_*`, `gold_encodings`, `gold_depth`,
  `gold_noise`, `ablation_scale`), and the full application and Fashion-MNIST runs, which
  take hours and need downloads. Their frozen outputs are protected by manifests,
  checksums and the code audit.

## Things to know

- **The scope is frozen.** Do not start a new search for a dataset where quantum wins, and
  do not add seeds. Any new diagnostic must be agreed first, applied to both sides, and
  stored separately from the original results.
- **Two bugs were found and fixed earlier**: a D2 rescaling that broke the ZZ kernel, and
  a matched MLP that collapsed on some seeds. Afterwards the VQC got a better loss,
  threshold and (for ZZ) input scale. First-version results are kept in
  `results/before_fixes/`. `docs/ai_usage_log.md` records each step.
- **Application results are frozen** with code fingerprints. `models_quantum.py` changed
  after they were produced; `experiments/audit_application_code.py` provides regression evidence that default model behavior is unchanged, and `make_application_report.py` checks that proof.
- **Fashion-MNIST is exploratory.** It expanded a 3-run pilot after its results were
  seen. The QCNN beats a same-size CNN on average, but the intervals include zero.
- **The figures put their conclusions in their titles**, set by hand in `TITLES` in
  `make_figures.py`. If results change, update those titles.
- **Run times:** a full re-run of the core study takes about two hours on one CPU core;
  the application and Fashion runs take longer and need downloads (see the README).

## Files that exist locally but are not in git

| Path | What it is |
| --- | --- |
| `prompts/` | The AI prompts for each stage and their log (a copy of the log is `docs/ai_usage_log.md`) |
| `idea.txt` | The original QBoost idea note |
| `Q Horizon 2026 - Problem Statement and Judging Rubric.pdf` | The competition brief; not redistributed |
| `.venv/`, `.data/` | Python environment and downloaded datasets; recreate as in the README |
| `submission_metadata.json` | Team details for the PDFs, once someone creates it (task 2) |

`HANDOVER.md` and `TASKS.md` are internal notes. Task 8 decides whether to commit them.

## Things that live outside the repo

- **Old slide deck:** https://claude.ai/artifact/WgikzYax4TLBzmhQQFkPCf. **Superseded** by
  `slides/presentation.pdf`; do not present from it.
- **Early plan document:** https://claude.ai/artifact/7yzKJzLqRRGcET4GUWLdw8. This is the
  plan from before the experiments. `PROJECT_PLAN.md` is the current version.

## Judging rubric, for reference

Working solution 20 · quantum model design 20 · fair comparison 20 · depth of insight 15 ·
code and report quality 10 · presentation 15. Ties are broken by the fair-comparison
score, then by depth of insight.

Where each is covered:
- **Working solution:** tests, quick modes and the fresh-clone check.
- **Design:** report Section 2, slide 2 and `docs/design_choices.md`.
- **Fairness:** report Section 3, `evaluate.py`, the equal budgets, the two disclosed bug
  fixes and the automatic number check.
- **Insight:** the Fourier copy, the classical twins, the D2 audit and the two failed
  predictions.
- **Presentation:** slides, speaker notes and the Q&A sheet.
