# Project progress and recommended next step

Updated: 20 November 2026.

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

## Recommended next step

**Review the saved training histories, then finish a focused report using the
evidence already collected. Do not begin another search for a favorable dataset
or automatically add more seeds.**

1. Inspect all saved CNN/QCNN candidate losses and training/validation
   accuracies, especially weak CNN runs and the QCNN's lower average accuracy
   at 1,000 versus 200 labels. Determine what can be explained from existing
   records. A low test score alone does not diagnose an implementation bug or
   failed optimization.
2. Check implementation and optimization fairness. If a concrete unresolved
   concern remains, agree on one limited diagnostic before running it, such as
   training both architectures for more updates on fixed existing splits.
   Apply changes symmetrically where relevant, preserve every original result,
   and store diagnostic outputs separately. No additional training is currently
   necessary merely to produce the report.
3. Freeze the experiment scope and update the four-page report and five-minute
   presentation around the unified question above. Present all matched-input
   baselines, the observed QCNN/CNN difference, variability and uncertainty.
   Parameter counts alone do not explain performance, and the fixed 200-update
   protocol does not establish each architecture's best achievable accuracy.
4. Add the team's actual names, contributions and repository URL using
   `submission_metadata.example.json` as a template. Attribution is still
   incomplete; do not invent contributions.
5. Rebuild and visually review the submission PDFs, verify the competition
   formatting requirements, and rehearse the explanation of the narrow result.

`report/submission.pdf` and `slides/presentation.pdf` currently describe the
application experiments. **They have not yet been updated to include the
Fashion-MNIST ten-run results.** Keep the distinction clear when reviewing or
sharing those files.

## Files to read

- [Ten-run comparison](results/fashion_repeats/repeated_comparison.md)
- [All-method results](results/fashion_repeats/summary.md)
- [Every paired CNN/QCNN result](results/fashion_repeats/paired_runs.csv)
- [Variation and paired intervals across runs](results/fashion_repeats/repeated_comparison.csv)
- [Fashion experiment design and commands](docs/fashion.md)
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
