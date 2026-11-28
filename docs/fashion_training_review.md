# Read-only review of the Fashion-MNIST training histories

Reviewed 28 November 2026. No models were retrained, no runs removed, and no
frozen outputs changed. Sources are the selected trial in each
`results/fashion_repeats/seed_*/budget_*/*.json` and the saved paired results.

## What the records show

Mean training, validation and test accuracy over ten runs:

| Total labels | Model | Training | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| 50 | QCNN | 91.25% | 89.00% | 90.25% |
| 50 | CNN | 90.00% | 90.00% | 86.98% |
| 200 | QCNN | 95.50% | 93.75% | 94.06% |
| 200 | CNN | 94.00% | 91.75% | 92.12% |
| 1,000 | QCNN | 93.99% | 94.25% | 93.44% |
| 1,000 | CNN | 91.69% | 91.75% | 90.67% |

The CNN's low test scores do not all have the same signature:

- **1,000 labels, seed 2:** training 66.375%, validation 65%, test 65.3%.
  Selected-trial mean minibatch loss falls only from 0.6809 in the first 50
  updates to 0.6349 in the last 50. This is consistent with weak fitting under
  the fixed protocol, rather than a strong fit that fails only on test data.
  It does not establish a code bug or a unique cause.
- **50 labels, seed 0:** training 80%, validation 70%, test 77.45%; fitting is
  also weak. The ten-example validation set makes candidate selection noisy.
- **50 labels, seed 9:** training 90%, validation 100%, test 76.5%. This is a
  different pattern: a favorable result on just ten validation images did not
  generalize to the official test set. It is not evidence that every low CNN
  score is an optimization failure.
- **50 labels, seed 5:** training 77.5%, validation 80%, test 79.4%; another
  weak fit under the selected settings.

Every one of these runs belongs in the comparison. A method's reliability
under a declared training budget is part of its measured behavior. We do not
discard, replace or selectively retrain low runs.

## Why more images need not improve this learning curve

The experiment fixes **200 updates of 25 sampled images**, not the number of
epochs. Each candidate therefore sees 5,000 sampled image presentations:

| Total label budget | Fitting images | Expected presentations per fitting image |
| --- | ---: | ---: |
| 50 | 40 | 125 |
| 200 | 160 | 31.25 |
| 1,000 | 800 | 6.25 |

At 1,000 labels, QCNN seed 6 has training accuracy 88.75%, validation 93% and
test 89.75%. Other seeds also vary. Meanwhile, the PCA representation and
validation-selected learning rate change with each seed/budget. Those facts
make the nonmonotonic mean plausible, but this experiment does not isolate
whether optimization, preprocessing, selection or sampling causes it.

## How to explain it to judges

“We measured performance under one fixed update budget, not every model's best
possible accuracy. The QCNN is more stable than this CNN across our ten runs,
but its mean advantage remains uncertain and the MLP/SVM have higher means.
Some weak CNN runs fit poorly; another looked good on a very small validation
set and generalized poorly. All were retained. More training or a different
representation would require a separate, explicitly declared experiment.”

PCA coordinates have no natural image-neighborhood order. Both convolutional
models consume those same coordinates, but that is not a general comparison
against well-tuned image CNNs. The protocol and adaptation differences from
the original paper remain in [fashion.md](fashion.md).
