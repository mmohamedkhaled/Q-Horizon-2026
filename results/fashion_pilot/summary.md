# Fashion-MNIST QCNN learning curves

Fashion-MNIST 0 (T-shirt/top) versus 1 (trouser)

PILOT: exploratory results; not confirmatory evidence.

Accuracy is mean across seeds; error bars are seed standard deviations, not confidence intervals.
Paired intervals condition on fitted models, exclude retraining uncertainty, and are not adjusted for multiple comparisons.
The full-pixel SVM receives additional features and is a separate application reference.
Training and inference times are classical CPU/simulator measurements; no hardware speedup claim.

| Label budget | Model | Test accuracy | Seed SD |
| --- | --- | --- | --- |
| 50 | qcnn | 0.8897 | 0.0560 |
| 50 | cnn_matched | 0.8833 | 0.0952 |
| 50 | mlp_matched | 0.9412 | 0.0013 |
| 50 | logistic | 0.9448 | 0.0024 |
| 50 | rbf_svm | 0.9458 | 0.0028 |
| 50 | angle_kernel | 0.9365 | 0.0167 |
| 50 | pixel_rbf_svm | 0.9480 | 0.0039 |
| 200 | qcnn | 0.9423 | 0.0068 |
| 200 | cnn_matched | 0.9250 | 0.0185 |
| 200 | mlp_matched | 0.9543 | 0.0053 |
| 200 | logistic | 0.9563 | 0.0086 |
| 200 | rbf_svm | 0.9648 | 0.0055 |
| 200 | angle_kernel | 0.9598 | 0.0071 |
| 200 | pixel_rbf_svm | 0.9658 | 0.0173 |
| 1000 | qcnn | 0.9440 | 0.0017 |
| 1000 | cnn_matched | 0.8462 | 0.1673 |
| 1000 | mlp_matched | 0.9622 | 0.0085 |
| 1000 | logistic | 0.9682 | 0.0042 |
| 1000 | rbf_svm | 0.9768 | 0.0023 |
| 1000 | angle_kernel | 0.9775 | 0.0048 |
| 1000 | pixel_rbf_svm | 0.9853 | 0.0037 |

See metrics.csv for training/validation accuracy and timings; paired_accuracy.csv for paired differences.
No conclusion about quantum superiority is generated automatically.
