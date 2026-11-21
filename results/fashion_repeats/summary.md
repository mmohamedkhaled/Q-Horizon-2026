# Fashion-MNIST QCNN learning curves

Fashion-MNIST 0 (T-shirt/top) versus 1 (trouser)

PILOT: exploratory results; not confirmatory evidence.

Accuracy is mean across seeds; error bars are seed standard deviations, not confidence intervals.
Paired intervals condition on fitted models, exclude retraining uncertainty, and are not adjusted for multiple comparisons.
The full-pixel SVM receives additional features and is a separate application reference.
Training and inference times are classical CPU/simulator measurements; no hardware speedup claim.

| Label budget | Model | Test accuracy | Seed SD |
| --- | --- | --- | --- |
| 50 | qcnn | 0.9024 | 0.0416 |
| 50 | cnn_matched | 0.8698 | 0.0705 |
| 50 | mlp_matched | 0.9480 | 0.0087 |
| 50 | logistic | 0.9477 | 0.0067 |
| 50 | rbf_svm | 0.9517 | 0.0083 |
| 50 | angle_kernel | 0.9418 | 0.0127 |
| 50 | pixel_rbf_svm | 0.9502 | 0.0064 |
| 200 | qcnn | 0.9406 | 0.0134 |
| 200 | cnn_matched | 0.9212 | 0.0290 |
| 200 | mlp_matched | 0.9595 | 0.0083 |
| 200 | logistic | 0.9608 | 0.0075 |
| 200 | rbf_svm | 0.9680 | 0.0053 |
| 200 | angle_kernel | 0.9637 | 0.0089 |
| 200 | pixel_rbf_svm | 0.9675 | 0.0096 |
| 1000 | qcnn | 0.9344 | 0.0169 |
| 1000 | cnn_matched | 0.9067 | 0.0908 |
| 1000 | mlp_matched | 0.9604 | 0.0050 |
| 1000 | logistic | 0.9687 | 0.0028 |
| 1000 | rbf_svm | 0.9755 | 0.0028 |
| 1000 | angle_kernel | 0.9769 | 0.0029 |
| 1000 | pixel_rbf_svm | 0.9832 | 0.0027 |

See metrics.csv for training/validation accuracy and timings; paired_accuracy.csv for paired differences.
No conclusion about quantum superiority is generated automatically.
