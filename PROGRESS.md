> **Final team update (28 November):** Attribution has been filled for
> **sudo win --prize**: Mohamed Anan, Bavly Peter, Mohamed Khaled and Ziad Eliwa.
> Technical roles follow commit evidence; Ziad is assigned presentation/Q&A.
> See `submission/TEAM.md`. The named PDFs and final ZIP build successfully.
> GitHub rejected the requested public-visibility change because the connected
> account has push permission but no admin permission; the owner must finish it.

# Project progress and recommended next step

Updated: 28 November 2026.

## What we are investigating

We compare small quantum classifiers with classical models on public
classification datasets under the competition's ten-qubit limit. The question
is whether a quantum model offers a useful benefit once the comparison includes
identical inputs, sensible classical alternatives, and repeated training runs.

All quantum experiments so far use simulators. We have not demonstrated a
hardware runtime advantage, an asymptotic computational speedup, or a
quantum-state-copy advantage.

## Work completed

- Added pathology review, manufacturing inspection and truck-fault diagnosis
  experiments with training-only preprocessing, validation/calibration splits,
  decision thresholds, inspection budgets and error-cost evaluation.
- Added classical representations that test whether an apparent quantum-kernel
  benefit comes from the representation rather than quantum computation.
- Investigated a numerical discrepancy between equivalent angle kernels and
  reran the affected models using a shared analytic expression. Corrected
  results are separate from the preserved original outputs.
- Tested a QCNN on simulated quantum states. It did not beat the tested
  classical measurement baselines.
- Implemented an eight-qubit Fashion-MNIST QCNN inspired by Hur, Kim and Park
  (2022), with a 45-parameter QCNN, a 44-parameter CNN, a 41-parameter MLP,
  logistic regression, RBF SVM and classical angle-kernel controls.
- Completed a three-run Fashion-MNIST pilot and expanded it to ten runs at
  each of three image counts. All original results were retained.

The application code, frozen outputs, figures and generated application
report/slides are included in the repository. Original public dataset archives
and local deployment bundles remain excluded by `.gitignore`.

## Latest experiment: Fashion-MNIST

Task: distinguish class 0 (T-shirt/top) from class 1 (trouser). The class pair
was taken from the paper, not selected by searching for a favorable result.

Each labeled-image budget includes 80% fitting images and 20% validation
images. PCA and angle scaling are fitted only on fitting images. All models
share fitting/validation examples within a run. The official 2,000-image test
partition is used after choosing each model's settings.

Except for the explicitly separate full-pixel SVM, every model receives the
same eight PCA features, scaled into eight rotation angles. The QCNN encodes
these using one RY rotation per qubit. PCA components are not spatially
neighboring pixels; this limits how naturally a classical convolutional
architecture fits the representation.

Each neural model uses 200 training updates, a batch size of 25, persistent
Adam state and three candidate learning rates. Other methods also receive
three candidate configurations. Equal candidate counts and similar parameter
counts do not imply equal computational cost or equivalent model flexibility.

Each of ten seeds changes starting weights, minibatches and fitting/validation
image selection. This tests the variability of the whole training procedure,
not initialization alone. There are 210 completed model runs: seven methods,
three image counts and ten seeds, with three tuning candidates per model run.

### Average test accuracy across ten runs

| Method | 50 labeled images | 200 labeled images | 1,000 labeled images |
| --- | ---: | ---: | ---: |
| Quantum QCNN | 90.25% | 94.06% | 93.44% |
| Matched classical CNN | 86.98% | 92.12% | 90.67% |
| Matched classical MLP | 94.80% | 95.95% | 96.04% |
| Logistic regression | 94.77% | 96.08% | 96.87% |
| RBF SVM | 95.17% | 96.80% | 97.55% |
| Classical angle-kernel SVM | 94.18% | 96.37% | 97.69% |
| Full-pixel RBF SVM (784 inputs) | 95.02% | 96.75% | 98.32% |

Source: [complete results](results/fashion_repeats/summary.md).

### What the results establish

The QCNN has higher observed mean accuracy than this matched CNN at all three
budgets, wins 7/10, 6/10 and 6/10 paired runs respectively, and has lower
run-to-run standard deviation. Poor CNN runs are real observations under this
protocol and remain included. They must not be removed to improve an average.

However, approximate paired 95% intervals across seeds for the QCNN-minus-CNN
accuracy difference include zero at every budget:

| Labeled images | Mean difference (percentage points) | Approximate interval |
| --- | ---: | ---: |
| 50 | +3.27 | -1.47 to +8.01 |
| 200 | +1.94 | -0.87 to +4.75 |
| 1,000 | +2.77 | -4.09 to +9.63 |

These intervals condition on this dataset and shared test set; with only ten
runs and uneven training outcomes, their approximation can be imperfect.
Separate test-case bootstrap intervals in `paired_accuracy.csv` condition on
the fitted models and do not replace uncertainty across training runs.

The similarly sized MLP and all other tested classical methods achieve higher
mean accuracy than the QCNN at every image count. The full-pixel model receives
additional information and must be labeled separately in comparisons.

The defensible finding is:

> Under the tested limited-data training settings, the QCNN achieved higher
> average accuracy and lower variability than a similarly sized CNN. That
> advantage did not extend to the similarly sized MLP or stronger classical
> controls using the same inputs.

This is evidence about these architectures and training settings, not a proof
that quantum classifiers are generally superior. Expanding the pilot after
inspecting its test results also makes this an exploratory study, not an
independent confirmation on fresh data.

## How this fits the earlier experiments

The application experiments did not show a consistent practical quantum
advantage. In the synthetic kernel task, a classical density representation
matched the quantum kernel's predictions. Equivalent angle kernels also match
after the numerical correction. In Fashion-MNIST, the outcome depends strongly
on which classical baseline is chosen.

A coherent report question is therefore:

> Does an apparent quantum classification benefit survive stronger classical
> baselines, equivalent representations and practical evaluation?

Our present evidence supports careful, qualified answers to that question.
It does not establish that quantum learning has no advantage on other tasks.

## Status on 22 November 2026

The experiment scope is **frozen**. The report and slides have been rebuilt around the
unified question above:

- `report/submission.pdf` (4 pages) and `slides/presentation.pdf` (7 timed slides plus 1
  backup) now cover the whole study: the D1/D2/D3 spectrum, the application decisions and
  the Fashion-MNIST ten-run results. Their sources are `report/submission.html` and
  `slides/slides.html`. `python build_submission.py` rebuilds them and fails if any quoted
  number differs from the saved results.
- The earlier application-only PDFs are kept as `report/application_appendix.pdf` and
  `slides/application_slides.pdf`.
- The Fashion results are reported with all matched-input baselines, the paired
  intervals across seeds, and the note that the study is exploratory.

What remains is listed in [TASKS.md](TASKS.md). In short:

1. **Team-only tasks.** Names, roles, contributions and the repository URL go in
   `submission_metadata.json` (copy the example). Also needed: the AI-review sentence, the
   organizer questions, and making the repository public. Attribution is still
   incomplete; do not invent contributions.
2. **Human review.** Read the PDFs, rehearse the talk to 5:00, and run a Q&A rehearsal.
3. **Optional, read-only.** Inspect the saved CNN/QCNN training histories, especially the
   weak CNN runs and the QCNN's lower mean at 1,000 than at 200 labels. A low test score
   alone does not diagnose a bug. Do not start another search for a favourable dataset
   or add seeds. Any new diagnostic must be agreed first, applied symmetrically, and
   stored separately from the original results.

## Files to read

- [Ten-run comparison](results/fashion_repeats/repeated_comparison.md)
- [All-method results](results/fashion_repeats/summary.md)
- [Every paired CNN/QCNN result](results/fashion_repeats/paired_runs.csv)
- [Variation and paired intervals across runs](results/fashion_repeats/repeated_comparison.csv)
- [Fashion experiment design and commands](docs/fashion.md)
- [Competition report source](report/submission.html) and [slides source](slides/slides.html)
- [Application results](report/application_results.md)
- [Application design](docs/applications.md)
- [AI usage record](docs/ai_usage_log.md)

The saved manifests and prediction checksums support auditing completed runs.
Git attributes preserve frozen result files byte-for-byte, including their
original line endings, so publishing does not invalidate recorded checksums.
Training runners intentionally reject changes to their recorded code or
environment when resuming. The documentation does not require retraining.

Paper motivating the Fashion experiment:
[Hur, Kim and Park (2022)](https://arxiv.org/abs/2108.00661).
The implementation is a documented adaptation, not an exact numerical
replication; see [the differences](docs/fashion.md#differences-from-the-paper).


## Final review on 28 November

The latest upstream VQC improvements and consolidated deliverables have been
reviewed. The report now distinguishes the example VQC's 17 parameters from
the 17-26 parameters in tuned four-input headline fits. It separates the fixed
Fourier copy diagnostic from tuned classification results and describes the
Fourier span as containing, rather than equaling, the circuit's function set.
Full-data truck references disclose their 25-fold larger fitting population.
Later model-development decisions are explicitly exploratory.

All seven Fashion methods are in the report. A read-only training-history
review found both weak-fitting CNN runs and a run with a favorable tiny
validation set but poor test performance. No runs were discarded or retrained.
See [the review](docs/fashion_training_review.md).

The current finish command is `python prepare_submission.py --final` after
supplying registered team details and truthful human-review text in the local
metadata file. Read [submission/README.md](submission/README.md). The deadline
is 28 November, 23:59 Cairo, according to the original brief; the upload link
and any later instructions must come from organizer communications.
