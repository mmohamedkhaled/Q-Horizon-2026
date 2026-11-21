# QCNN versus matched CNN: ten training runs

All original runs are included. Same image counts, architectures, tuning choices and training updates.
Each seed changes initialization, minibatches and the paired training/validation image selection, as in the pilot.
This expands an inspected pilot; it is exploratory, not independent confirmation.

| Labeled images | QCNN average | CNN average | QCNN wins | CNN wins | Ties |
| --- | --- | --- | --- | --- | --- |
| 50 | 90.25% | 86.98% | 7 | 3 | 0 |
| 200 | 94.06% | 92.12% | 6 | 4 | 0 |
| 1000 | 93.44% | 90.67% | 6 | 4 | 0 |

`paired_runs.csv` shows every individual result; no poorly performing run is discarded.
`repeated_comparison.csv` includes variability, counts below 80% accuracy, and approximate paired t intervals across seeds.
Those intervals condition on this dataset/test set, assume independent seed runs, and can be sensitive to skewed results with only ten runs.
The 80% threshold is descriptive, chosen after the pilot; it does not diagnose a training failure.
Test-case bootstrap intervals remain separately available in `paired_accuracy.csv`.
See `summary.md` for ALL classical baselines; QCNN-versus-CNN results alone do not establish superiority over classical classification.
