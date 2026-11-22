# Fashion-MNIST QCNN experiment

Question: **Does an eight-qubit QCNN achieve better held-out classification
accuracy than strong classical controls when labeled examples are scarce?**
This is an experiment, not a promised quantum advantage or computational speedup.
The extension is isolated from the existing application experiments and their outputs.
Its ten-run results are summarised in the competition report (`report/submission.pdf`,
Section 6) and on slide 6, with all matched-input baselines and the paired intervals.

## Data and encoding

Use the official Fashion-MNIST train/test partitions, predefined classes **0
(T-shirt/top) and 1 (trouser)**, as in Hur, Kim and Park (2022). There are 12,000
training and 2,000 test images for these classes. The task was chosen from the
paper, not by searching pairs for a favorable outcome.

Download the original gzip/IDX files from the dataset authors' repository and
verify SHA-256 checksums published by Keras. No TensorFlow or PyTorch dependency
is required. Original pixels are divided by 255 and flattened in row-major order.
Fit PCA with eight components **only on fitting images**, then fit a component-wise
min/max scaler to [0, pi] on those same images. Held-out values outside training
ranges are clipped. One RY rotation per qubit loads those eight angles; it does
not use amplitude encoding. PCA ordering does not represent spatial pixel adjacency.

Each labeled budget includes **80% fitting and 20% validation** images. Both
partitions are balanced and nested across budgets within each seed. PCA cannot
use larger-budget images when evaluating a smaller budget. All models share
the exact same examples and splits. No unlabeled extra training images are used.

## Models and selection

| Model | Input | Purpose |
| --- | --- | --- |
| QCNN | Same eight PCA angles | Paper circuit 9b, 45 parameters, eight qubits |
| Matched CNN | Same eight PCA angles | Two conv/maxpool stages and dense output, 44 parameters |
| Matched MLP | Same eight PCA angles | Four hidden units, 41 parameters |
| Logistic regression | Same eight PCA angles | Simple strong control |
| RBF SVM | Same eight PCA angles | Flexible classical control |
| Classical angle-fidelity kernel SVM | Same eight PCA angles | Encoded representation without trainable QCNN |
| Full-pixel RBF SVM | All 784 scaled pixels | Separate application reference; more input information |

The QCNN uses three shared 15-parameter SU(4) convolution filters. Discarded
qubits receive no subsequent gates, so pooling is implicit; readout is on qubit 4.
The eight-qubit circuit remains below the competition's ten-qubit cap. The
matched CNN uses Conv1D(1->3,kernel=2,padding=1), ReLU, maxpool2,
Conv1D(3->3,kernel=2,padding=1), ReLU, maxpool2, and Dense(6->2).

Each model receives exactly three candidate configurations. Neural learning rates
are .003, .01 and .03; the default is 200 Adam updates, batch size 25, cross entropy.
Adam state persists across updates. Neural models share the same sampled batch
indices for a given seed. They do not share initialization distributions because
quantum gate angles and classical weights have different roles. Logistic/kernel
SVM C values are .1, 1, 10; RBF candidates are (C=1,gamma=scale),
(C=10,gamma=scale), (C=10,gamma=.01). SVMs use their normal convergence criteria.
Equal candidate counts do not mean equal compute or identical model complexity.

Select by validation accuracy; exact ties choose the first predefined candidate.
Retain that fitted model without refitting or consuming validation labels for
training. Only then evaluate the official test set. Training accuracy and all
candidate validation results are saved. Test results do not select hyperparameters.

## Differences from the paper

This is a **controlled adaptation**, not an exact numerical replication:

- Flatten original images directly. The authors' current code instead resizes
  28x28 to 784x1 before PCA, which interpolates rather than simply flattening.
- Scale each component using fitting-set ranges. The authors' code separately
  rescales the test set using its own extrema, giving train/test different mappings.
- Keep Adam state across all classical training updates. The authors' inspected
  CNN code constructs the optimizer inside the update loop, resetting its state.
- Add a separate validation partition, explicit total label budgets, strong SVM
  controls, nested learning curves, and source/environment/checkpoint provenance.
- Use Adam for every neural model; the paper also considered Nesterov momentum.

These differences must be reported, especially if original paper results do not
reproduce. A fair reimplementation may eliminate an originally reported gap.

## Run in PowerShell

The agent performs short tests only. Run the dataset download yourself:

```powershell
.\.venv\Scripts\python.exe -u -m experiments.fashion --download-only
```

First run a small real-data check (one seed, 50 labels, normal 200 updates):

```powershell
.\.venv\Scripts\python.exe -u -m experiments.fashion --sizes 50 --seeds 0 --output results/fashion_check --resume
```

Then the exploratory pilot (50, 200, 1,000 labels; three seeds):

```powershell
.\.venv\Scripts\python.exe -u -m experiments.fashion --pilot --resume
```

Full predefined sweep (50, 100, 200, 500, 1,000, 4,000, 12,000 labels; five seeds):

```powershell
.\.venv\Scripts\python.exe -u -m experiments.fashion --resume
```

### Extend the completed pilot to ten runs

After inspecting the original pilot, we chose to repeat the same comparison
with seeds 0 through 9, keeping sizes 50/200/1,000 and 200 training updates.
The original three seeds are reused, including every poor run. All seven models
are retained so the stronger classical controls stay visible. Run:

```powershell
.\.venv\Scripts\python.exe -u run_fashion_repeats.py
```

Rerun the same command after an interruption. It verifies the original pilot's
source, environment and saved predictions, copies its completed checkpoints to
`results/fashion_repeats`, then trains only the missing runs. The original pilot
is preserved. `--prepare-only` verifies and copies without training.
`--summary-only` rebuilds summaries after all ten runs finish.

Read `results/fashion_repeats/repeated_comparison.md` for averages and how often
each model won. `paired_runs.csv` contains every CNN/QCNN result. The original
all-model summaries and test-case intervals are also generated. The new report
separately includes approximate paired t intervals across seeds and descriptive
counts below 80% accuracy. That threshold was chosen after the pilot, before
the seven additional runs; it does not diagnose a training failure.

Each seed changes initialization, sampled batches AND the fitting/validation
image selection, as in the original pilot. This is variability of the whole
training procedure, not an isolated initialization experiment. Expanding seeds
after viewing the pilot remains exploratory because the dataset and test set
are reused. Ten runs do not establish an advantage across other datasets.

Training can take hours. Each model is checkpointed after all its candidates
finish; resuming skips completed models but restarts an interrupted model's
candidates. Pilot/check/full directories are separate and do not share checkpoints.
Changes to source, environment or run configuration require a new output directory.
At the largest size the callable angle kernel alone has a 9,600x9,600 float64
matrix (~737 MB), with additional SVM/process memory. Its temporary arrays are
blocked, but several GB of free memory are advisable. Use smaller explicit sizes
in a separate output directory if necessary; report the changed scope.

## Read results

Completed runs produce `summary.md`, `metrics.csv`, `learning_curves.csv`,
`learning_curves.png`/`.pdf`, `paired_accuracy.csv`, per-model candidate histories,
and per-case predictions. Split files retain original official dataset indices
and fitted PCA/scaler parameters. A manifest fingerprints code, dependencies,
configuration and source data. Incomplete runs cannot produce a final summary.

Error bars are standard deviations across seeds. Paired intervals resample
test cases within each class and average correctness across the same fitted
seed models. They exclude retraining uncertainty and are not corrected for
multiple comparisons. Do not describe one favorable size/baseline as a general
quantum advantage. For a confirmatory claim, predefine the primary budget and
comparator before examining pilot test outcomes; inspecting the pilot makes
subsequent overlapping test-set comparisons exploratory.

The limited validation samples at the smallest budgets make model selection
noisy. Fixed 200-update training tests a specific optimization budget, not every
model's best achievable accuracy. PCA, clipping and feature ordering can affect
the outcome. Strong raw-image models may outperform every compressed model.
All quantum predictions are ideal simulator expectations. Timings describe CPU
simulation, not hardware runtime; no fewer-copy or asymptotic-speedup claim is made.

## Sources

- Paper: https://arxiv.org/abs/2108.00661
- Authors' implementation: https://github.com/takh04/QCNN
- Dataset and license: https://github.com/zalandoresearch/fashion-mnist
- Checksum source: https://github.com/keras-team/keras/blob/master/keras/src/datasets/fashion_mnist.py
- Architecture attribution/license: [third_party/QCNN_NOTICE.md](third_party/QCNN_NOTICE.md)
