> **Final team update (28 November):** Attribution has been filled for
> **sudo win --prize**: Mohamed Anan, Bavly Peter, Mohamed Khaled and Ziad Eliwa.
> Technical roles follow commit evidence; Ziad is assigned presentation/Q&A.
> See `submission/TEAM.md`. The named PDFs and final ZIP build successfully.
> GitHub rejected the requested public-visibility change because the connected
> account has push permission but no admin permission; the owner must finish it.

# Finalization status - 28 November 2026

The November 22 task list below is retained as planning history. Its dates and
pending technical-review assignments are superseded by the final preparation.
Read [submission/README.md](submission/README.md) for the current hand-in steps.

Completed in the final review: latest GitHub commits read; model changes and
frozen-result compatibility reviewed; report/slides and fairness caveats
updated; all Fashion methods retained; primary reference records checked;
training histories reviewed without retraining; final-build identity checks,
PDF limits and result-integrity audits automated.

Still team-only: registered names/team, actual contributions and human AI-review
statement; actual organizer upload link/updates; judge access to the repository;
final aloud rehearsal and the actual submission. The original brief does not
explicitly require a public repository or a fixed number of slides. No email,
visibility change or submission is authorized merely by this checklist.

No new experiments, additional seeds or dataset searches are needed.

---

# Remaining tasks before submission

Written 22 November 2026 (Sunday). **Deadline: Saturday 28 November, 23:59 Cairo time.**
Presentation: Monday 30 November. Aim to submit on **Friday 27 November** so a problem
on the last day does not cost the entry.

The experiments are finished and frozen. The report (`report/submission.pdf`) and slides
(`slides/presentation.pdf`) are built and every number in them is checked against the
results. What is left is mostly work only the team can do: names, contributions,
judgement, rehearsal and submitting.

Owners use the four roles from `PROJECT_PLAN.md`; write a name next to each role:

- **A** quantum models: ______
- **B** classical models and evaluation: ______
- **C** physics, applications and Fashion-MNIST: ______
- **D** integration, report and slides: ______

## Overview

| # | Task | Owner | Due | Blocks |
| --- | --- | --- | --- | --- |
| 1 | Send the organizer questions (draft below) | D | Sun 22 Nov | 14 |
| 2 | Fill in `submission_metadata.json` | All, collected by D | Tue 24 Nov | 3, 14 |
| 3 | Replace the remaining `[TEAM]` markers in the Markdown docs | D | Wed 25 Nov | 12 |
| 4 | Read the report end to end and mark errors | All | Tue 24 Nov | 14 |
| 5 | Check the 12 references against the publisher pages | B | Wed 25 Nov | 14 |
| 6 | Agree the talk split and rehearse to 5:00 | All | Thu 26 Nov | 10 |
| 7 | Re-run the setup on a second machine | B | Thu 26 Nov | 12 |
| 8 | Review what will become public | D | Thu 26 Nov | 12 |
| 9 | Decide on the `Co-Authored-By` lines in commits | All | Thu 26 Nov | 11 |
| 10 | Q&A rehearsal with a demanding judge | All | Sun 29 Nov | |
| 11 | Commit, open a pull request, merge to `main` | D | Thu 26 Nov | 12 |
| 12 | Make the repository public and check the link | D | Fri 27 Nov | 14 |
| 13 | Prepare presentation-day logistics | D | Sun 29 Nov | |
| 14 | Final build and submission | D, checked by one other | Fri 27 Nov | |
| 15 | Optional: read-only look at Fashion training histories | C | only if 1 to 14 are on track | |

## Details

### 1. Send the organizer questions (D, today)
Reply to the email that brought the problem statement, using the draft at the end of this
file. **Done when** the email is sent; record the answers in `PROJECT_PLAN.md` ("Questions
for organizers"). If an answer changes what counts as an allowed dataset, tell D at once.

### 2. Fill in `submission_metadata.json` (all, collected by D, Tue 24 Nov)
Copy `submission_metadata.example.json` to `submission_metadata.json` and fill it in:
- the registered team name and the public repository URL;
- for each member: name, a short role, and what they actually did and verified;
- `ai_review`: one or two sentences in your own words on what you checked, changed or
  rejected in the AI assistants' output.

Do not invent contributions. **Done when** `python build_submission.py --final` succeeds;
it fails while any field is empty.

### 3. Replace the remaining `[TEAM]` markers (D, Wed 25 Nov)
Find them with `git grep -n "\[TEAM"`. They are in `report/report.md` (byline, AI and
contributions), `docs/ai_usage_log.md` (the "Who ran it" column and three "record your
edits" cells), `docs/qa_cheatsheet.md` (question 13) and the README "Team" section.
**Done when** `git grep "\[TEAM"` finds nothing except in `TASKS.md`, `build_submission.py` and
`tests/` (the builder's own markers for missing metadata).

### 4. Read the report end to end (all, Tue 24 Nov)
Each member reads `report/submission.pdf` and the slides and notes anything wrong,
unclear or overstated. Edit the text in `report/submission.html` or `slides/slides.html`,
never the PDFs, then run `python build_submission.py`. If you change a number, the build
tells you whether it still matches the results. **Done when** every member has signed
off, for example in the pull request.

### 5. Check the references (B, Wed 25 Nov)
References 1 to 6 and 8 were checked against publisher records on 14 November.
References 7 (Hur, Kim & Park), 9 (UCI), 10 (Fashion-MNIST), 11 (Pérez-Salinas et al.) and
12 (Schuld 2021) were added on 22 November and have not been checked by a person.
**Done when** each one is checked against its arXiv, journal or UCI page and any
correction is made in `report/submission.html`.

### 6. Agree the talk split and rehearse to 5:00 (all, Thu 26 Nov)
`slides/speaker_notes.md` has a script for each slide; the timed slides add up to about
4 min 35 s. Suggested split: slides 1–2, 3–4, 5, 6–7. Rehearse with a timer at least
three times, and put what you actually say back into the notes. **Done when** two
consecutive runs finish under 5:00.

### 7. Re-run the setup on a second machine (B, Thu 26 Nov)
A fresh clone was checked on 22 November on the main machine (see `HANDOVER.md`). Repeat
it on a different computer: follow the README Setup, then run `python -m pytest -q` and
`python -m experiments.bronze_d1 --quick`, and open `notebook.ipynb`. **Done when** all
tests pass and the quick run finishes; report anything that needed fixing.

### 8. Review what will become public (D, Thu 26 Nov)
Read `docs/ai_usage_log.md`, `README.md` and `PROGRESS.md` as an outside judge would.
`.gitignore` already excludes `prompts/`, `idea.txt`, the competition PDF and `.data/`.
Decide whether `HANDOVER.md` and `TASKS.md` (internal notes) should be committed or
kept local. **Done when** the team agrees that everything tracked by git is fine to
publish.

### 9. Decide on `Co-Authored-By` lines (all, Thu 26 Nov)
Existing commits credit the AI assistant with a `Co-Authored-By` line. That is consistent
with the AI-use statement, but it is the team's decision. **Done when** decided; rewriting
history is not needed either way.

### 10. Q&A rehearsal (all, Sun 29 Nov)
One person, or an AI assistant using `prompts/10_qa_rehearsal.md`, plays a demanding judge
and uses `docs/qa_cheatsheet.md` (19 questions). Every member must answer at least
three questions, including one outside their own part; the rubric scores whether every
member can explain the work. **Done when** everyone has answered, and the cheat sheet has
been tightened.

### 11. Commit, open a pull request, merge (D, Thu 26 Nov)
Commit today's changes on a branch (not directly on `main`), open a pull request, let at
least one other member review it, then merge. **Done when** `main` on GitHub matches the
final local copy.

### 12. Make the repository public (D, Fri 27 Nov)
This needs tasks 3, 7, 8 and 11 done first. In a private browser window, check that the
repository URL opens and that the README renders. **Done when** the URL in
`submission_metadata.json` works for someone who is not logged in.

### 13. Presentation-day logistics (D, Sun 29 Nov)
Keep `slides/presentation.pdf` on a USB drive and in email, check it on a borrowed laptop
and projector if possible, and bring the speaker notes. Slide 8 is a backup, for
questions only.

### 14. Final build and submission (D, checked by one other, Fri 27 Nov)
1. Run `python -m pytest -q` (all tests pass).
2. Run `python build_submission.py --final` (no `[TEAM]` fields; report at most 4 pages; 8 slides).
3. Open both PDFs and check every page.
4. Submit through the competition link: the repository link, `report/submission.pdf` and
   `slides/presentation.pdf`.
5. Keep the confirmation.

**Done when** the confirmation is received. The deadline is Sat 28 Nov, 23:59 Cairo time.

### 15. Optional: Fashion training histories (C, only if 1 to 14 are on track)
Read the saved candidate losses and training/validation accuracies in
`results/fashion_repeats/seed_*/budget_*/*.json`. Look especially at the weak CNN runs and
at why the QCNN's mean is lower at 1,000 than at 200 labels. Write what the existing records
explain into `docs/fashion.md`. **No new training and no extra seeds.** This only prepares
an answer for the Q&A.

## Draft email to the organizers (task 1)

> Subject: Q Horizon 2026: questions on datasets, qubit count and submission
>
> Dear organizers,
>
> We are working on the Q Horizon 2026 challenge and have a few questions about the rules.
>
> 1. **Datasets.** Our main datasets are public: Breast Cancer Wisconsin, SECOM and the
>    Scania APS data from the UCI repository, and Fashion-MNIST. As controls we also use
>    data generated by code: `ad_hoc_data` from the qiskit-machine-learning library, and
>    ground states of an 8-spin Ising chain that we compute ourselves; the generator is in
>    our repository. Are these generated datasets acceptable as additional controls?
> 2. **Qubit limit.** Our quantum kernel computes state overlaps with the compute–uncompute
>    method, which uses n qubits (at most 8) instead of the 2n + 1 a swap test would need.
>    Is it right that the 10-qubit limit applies to the circuits we actually run?
> 3. **Submission.** The problem statement says the submission link is "to be added".
>    Where should we submit, and are a GitHub repository link, a PDF report and PDF slides
>    the expected formats? Should the repository be public by the deadline?
>
> Thank you,
> [TEAM: name, team name]
