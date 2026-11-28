# Project progress

## Completed work

The submission for **sudo win --prize** includes the original D1/D2/D3 study,
three application benchmarks, and the Fashion-MNIST QCNN comparison. The report
and slides are in `report/submission.pdf` and `slides/presentation.pdf`.

- Core classifiers, encoding/depth/noise comparisons and Fourier analysis.
- Pathology review, manufacturing inspection and truck-fault diagnosis with
  held-out evaluation and calibration-only policies.
- Explicit classical-equivalence controls and corrected angle-kernel results.
- Ten Fashion-MNIST runs per image budget, retaining the original pilot.
- Automated result-integrity checks, tests and PDF build validation.

## Fashion-MNIST: average test accuracy across ten runs

| Method | 50 labels | 200 labels | 1,000 labels |
| --- | ---: | ---: | ---: |
| QCNN | 90.25% | 94.06% | 93.44% |
| Matched CNN | 86.98% | 92.12% | 90.67% |
| Matched MLP | 94.80% | 95.95% | 96.04% |
| Logistic regression | 94.77% | 96.08% | 96.87% |
| RBF SVM | 95.17% | 96.80% | 97.55% |
| Classical angle-kernel SVM | 94.18% | 96.37% | 97.69% |
| Full-pixel RBF SVM | 95.02% | 96.75% | 98.32% |

All models share eight PCA inputs except the explicitly separate full-pixel
reference. Label budgets include fitting and validation images. The QCNN has
higher observed mean accuracy and lower variability than the matched CNN;
paired intervals across runs include zero at all three budgets. The MLP and
SVM have higher means. See [the full results](results/fashion_repeats/summary.md)
and [training-history review](docs/fashion_training_review.md).

## Interpretation

The central question is whether an apparent quantum classification benefit
survives stronger classical models and equivalent representations. The small
simulated experiments demonstrate no general quantum advantage. They show
that encoding, scale and baseline choice can change the headline.

Later model-development changes and the expanded image experiment are
exploratory. These findings do not rule out an advantage on other tasks or
larger systems. The experiment scope is complete; no additional dataset search
or training is needed for this submission.

## Submission

The repository README contains setup, reproduction and hand-in instructions.
The local ZIP in `artifacts/submission/` contains only the report and slides;
generated archives and diagnostic records are excluded from Git. Team roles
and AI use are stated in the report.
