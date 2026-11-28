# Final submission package

The report and slides are prepared for **sudo win --prize**, with the final
claims review applied. Names and technical roles follow the supplied roster
and commit evidence. Ziad Eliwa is assigned presentation delivery and Q&A;
this does not claim that he authored code or completed unrecorded checks. No
submission, email or repository-visibility change is performed automatically.

## Only the team can supply these

Copy `submission_metadata.example.json` to `submission_metadata.json` in the
repository root. Fill in:

- Registered team name.
- Each registered member's full name, short role and actual contribution.
  Add one entry per person, maximum four; remove unused entries.
- One or two sentences describing the team's actual checks, changes or
  rejections of AI-assisted work. Do not claim review that did not happen.
- Student IDs only if the organizer's form asks for them. They are optional
  metadata and are not printed into the report or package by this workflow.

The repository URL is already filled in. The local metadata JSON is ignored by Git.
It is used locally to build the report, attribution and final package; names
and contributions will naturally appear in those generated deliverables.
The final build also writes `submission/team_public.json`, a reproducible
attribution snapshot containing only the report's team name, names, roles,
contributions and AI disclosure. It excludes IDs and arbitrary private fields.
A fresh clone uses this snapshot unless a local metadata override is supplied.

Then run, from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -u prepare_submission.py --final
```

This checks saved result integrity and headline values, runs the test suite,
builds both PDFs, checks four-page/eight-slide limits, and writes
`submission/final_submission.zip`. It refuses blank or example identities.
It does not train or tune models. Both previous PDFs are preserved if page
checks fail. Short, factual contribution statements help preserve the layout;
the actual final build must still be checked after names are inserted.

## Files to hand in

- `report/submission.pdf`: maximum four-page report.
- `slides/presentation.pdf`: seven timed slides plus one Q&A backup.
- Repository link: https://github.com/mmohamedkhaled/Q-Horizon-2026

The ZIP also contains speaker notes, the generated attribution and validation
record. Submit the individual PDFs/link if the form requests them rather than
a ZIP. Follow the organizer's actual upload instructions.

The original brief gives the deadline as **28 November 2026, 23:59 Cairo**;
it literally leaves the submission link “to be added.” We cannot invent that
destination. Confirm any later organizer instructions and ensure judges can
access the repository. A public repository is not explicitly required by the
original PDF, so visibility must follow organizer instructions and team consent.
The owner must finish the requested public-access change. GitHub rejected the
visibility update: the connected account `Lotr2` has push permission but no
repository-admin permission. The repository remains **private**. The owner can
use repository Settings, Danger Zone, Change repository visibility, Public.

## Already prepared

- Complete comparison, including the stronger classical MLP/SVM results.
- Distinction between the example circuit and the tuned model sizes.
- Separate descriptions of Fourier copying and tuned classifier accuracy.
- Full-data truck references labeled as receiving more features and data.
- Exploratory development and uncertainty disclosed.
- References checked against primary publication/dataset records.
- Read-only Fashion training-history review and updated Q&A answers.
- Automatic validation of all 210 Fashion model checkpoints and preservation
  of the original three-run pilot.

`validation.json` records what was checked in the latest invocation. It is not
a receipt from the competition. Only use a final ZIP when that record says
`ready_for_external_submission: true` and its archive checksum matches. A failed
invocation does not validate a ZIP left over from an earlier attempt. The ZIP's
embedded validation record excludes its own checksum; the external record
contains it. This workflow cannot certify a human rehearsal,
member understanding, organizer approval or access permissions.

## Presentation

The talk is on **30 November**: five minutes plus three minutes of questions.
Use `slides/speaker_notes.md`; rehearse aloud and keep slide 8 for questions.
The main conclusion is that baseline and representation choices change the
headline, not that quantum learning is impossible or simulation is meaningless.
Every member should be able to explain the fairness limits and their own work.
