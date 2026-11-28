# Final submission review

Date: 28 November 2026. Scope: latest upstream changes, claims, frozen results,
build reliability and submission preparation. No new training or experiments.

## Upstream work incorporated

- `7849b87`: Bavly Peter's committed VQC loss, threshold and input-scale changes,
  rerun core results, ablation and additional tests.
- `fb3f4c1`: Mohamed Khaled's consolidated report/slides, checked headline
  figures, application-code regression audit, handover and task list.

These are statements about the inspected commits, not inferred registered
team membership or a substitute for actual contribution declarations.

## Scientific corrections applied

1. The illustrated two-layer VQC has 17 MSE parameters, or 18 with logistic
   output scaling. Tuned four-input headline fits have 17-26, so the 19-parameter
   MLP is a nominal size control, not an exact match to every selected model.
2. The fixed-MSE Fourier copy diagnostic is distinct from the improved tuned
   classifier comparison. The containing Fourier span permits more coefficient
   choices; performance differences cannot be attributed solely to convex
   versus nonconvex optimization.
3. D2's classical counterpart uses explicit density matrices from 2/3-qubit
   states, yielding 32/128 real features, rather than ambiguous “amplitude
   density features.” This is a small-state representation comparison, not a
   computational-advantage demonstration.
4. Full-feature Scania references also receive 25 times more fitting rows:
   48,000 + 12,000 calibration, versus 1,920 + 480. The report/slides label that
   additional information. The matched-input MLP comparison remains separate.
5. Core/application tuning counts, Fashion's three candidates and D3's fixed
   configurations are distinguished. Model-development adaptations following
   earlier results are disclosed as exploratory.
6. Application case-bootstrap intervals condition on fitted models/observed
   holdouts. Fashion intervals across seeds are a different uncertainty source.
   Neither establishes a general advantage or population-shift robustness.
7. All seven Fashion methods are reported. Low CNN runs remain included; their
   histories show different weak-fit/generalization patterns. See the separate
   read-only [training review](fashion_training_review.md).
8. Finite code-equivalence checks are described as regression evidence, not
   a proof over every future input. The build checks selected numerical
   snippets, image assets and PDF lengths; it cannot prove every prose claim.

## Primary-source reference check

Checked titles/authors/publication identifiers against the records below.
Where a journal page redirected behind access controls, the authors' arXiv
record supplied the journal reference/DOI. This was a bibliographic and claim-
scope check, not an independent replication of every cited paper.

| Report reference | Primary record |
| --- | --- |
| 1: Havlicek et al. | https://arxiv.org/abs/1804.11326 |
| 2: Schuld, Sweke and Meyer | https://arxiv.org/abs/2008.08605 |
| 3: Huang et al., power of data | https://arxiv.org/abs/2011.01938 |
| 4: Caro et al., generalization | https://arxiv.org/abs/2111.05292 |
| 5: McClean et al., barren plateaus | https://arxiv.org/abs/1803.11173 |
| 6: Cong et al., QCNN | https://arxiv.org/abs/1810.03787 |
| 7: Hur, Kim and Park | https://link.springer.com/article/10.1007/s42484-021-00061-x |
| 8: Neven et al., QBoost | https://arxiv.org/abs/0811.0416 |
| 9: UCI datasets | IDs 17, 179 and 421 at https://archive.ics.uci.edu/ |
| 10: Fashion-MNIST | https://arxiv.org/abs/1708.07747 |
| 11: Perez-Salinas et al. | https://quantum-journal.org/papers/q-2020-02-06-226/ |
| 12: Schuld, kernel methods | https://arxiv.org/abs/2101.11020 |

UCI lists SECOM with 591 features, while the downloaded numeric matrix has
590 sensor columns; the report avoids silently treating those as identical.
Scania's labels distinguish APS-related faults from other faults, not healthy
versus faulty trucks. Its penalty units are benchmark costs, not currency.

## Technical validation

`prepare_submission.py` checks the 210 Fashion model records, per-case
accuracies, paired test identities, source/prediction hashes, split separation
and preservation of all original pilot checkpoints. The application report
loader validates its manifests, corrections and recorded regression audit.
Tests cover final identity rejection, missing assets, page-overflow protection
and failed-package readiness. See the local `artifacts/submission/validation.json` for the most
recent actual run; test totals are not hardcoded into the submission.

The PDFs were visually inspected, including all report/slide pages and a
separate four-person long-name/contribution layout test. Synthetic layout
identities remain only in ignored `artifacts/`; they are never used in the
submission or presented as registered team facts. The report font was slightly
enlarged and the fairness section kept together across page breaks.

The final ZIP is gated on real team metadata and a passing test/build cycle.
An error leaves the ready flag false. Both old PDFs are preserved if either
new page count fails. Student IDs are optional local metadata and are not
automatically printed into public-facing files.

## Competition-rule check

The local four-page brief permits simulators and circuits up to ten qubits,
requires public classification data, and explicitly does not require beating
classical models. It requires a runnable notebook/repository with short README,
a maximum four-page PDF report with AI use and contributions, and a five-minute
talk plus three-minute Q&A. Registered teams have at most four members.

The deadline in that brief is 28 November 2026, 23:59 Cairo. Its submission
link is literally left “to be added.” A public repository, exactly eight
slides and a particular slide-file format are not explicit rules in that PDF.
The preparation uses PDF slides as a portable default. Any later organizer
instructions take priority; the team must provide them.

## Human-only completion

Registered identity, truthful personal contributions and actual human review
cannot be manufactured from Git authors or assistant test results. The upload
destination, repository access and any organizer updates must be confirmed.
The build cannot perform the team's rehearsal, answer questions on their
behalf, or certify external submission. Those limits are explicit in the
finalization README rather than hidden behind an automated “ready” label.


## Final attribution and access update

The user supplied the registered team name `sudo win --prize` and four member
names. Technical roles for Mohamed Anan, Bavly Peter and Mohamed Khaled follow
commit evidence. At the user's request, Ziad Eliwa is assigned presentation
delivery; no authored code or completed checks are asserted
for him. The review statement describes recorded AI-assisted development and
automated checks, recorded development and validation. No IDs are used.

Team attribution appears directly in the final report. Local metadata and
validation records remain Git-ignored; the hand-in ZIP contains only the two PDFs. The requested
public-access change was attempted but GitHub rejected it. API permissions show
`push: true`, `admin: false` for the connected `Lotr2` account. Only the owner or
another repository administrator can complete that change.
