# Speaker notes: five-minute talk

Seven timed slides total 4 minutes 35 seconds, leaving 25 seconds for pauses.
Slide 8 is a backup and is not part of the timed talk. Suggested split for up to
four presenters: slides 1-2, 3-4, 5, 6-7. Adjust once the registered speakers are
confirmed. Every member should understand the entire comparison.

The HTML build checks selected headline figures. These notes were reviewed
against those sources; they are not themselves automatically number-checked.
Use the exact qualifications below. Do not describe simulated states as
hardware measurements, or an observed mean lead as a proven advantage.

## 1. When does a quantum classifier earn its keep? - 35 seconds

"Our question is simple: when quantum classification looks better, does that
benefit survive a stronger classical comparison? We used public medical,
industrial and image data, with circuit-generated data and simulated quantum
states as controls. All circuits fit the ten-qubit cap. Six initial hypotheses
guided the core study. We kept our unsuccessful results and disclosed later
model improvements. Our contribution is a reproducible investigation of what
changes a quantum headline."

## 2. Encode, process, read - 45 seconds

"This is the example variational classifier. First, PCA compresses thirty
medical features to four, and each number sets a qubit rotation. Second,
trainable rotations and CNOT gates process those qubits. Third, one measured
expectation gives a score and a threshold gives the class. The illustrated
squared-loss model has seventeen parameters. Logistic output scaling adds one;
our tuned models can also change depth. We also tested quantum kernels, which
feed state similarities to an SVM, and convolutional quantum networks for
states and images. Everything was simulated; circuit simplicity does not by
itself establish a hardware benefit."

## 3. Matched inputs, validation and stronger rivals - 30 seconds

"Within each task, models share inputs and splits, with preprocessing fitted
only on training data. Tuned core comparisons use ten validation candidates;
images use three, and the state-classification configurations are fixed. Our
classical controls include neural networks near the nominal circuit size,
logistic regression and SVMs. We also test explicit equivalents of quantum
representations. Later loss, threshold and scale changes followed initial
results, so we report the development as exploratory."

## 4. The first comparison changes with the dataset - 50 seconds

"On medical data, classical models reach around ninety-six percent. The quantum
kernel ties them; the variational circuit is slightly behind. On circuit-made
data, the quantum kernel reaches one hundred percent against eighty-three
point three for the RBF SVM. That looks like a quantum win until we ask what
each model knows about the representation. A classical model given explicit
density features also reaches one hundred percent. And on simulated Ising
states, ordinary measurements followed by classical learning are competitive
with the quantum network. The label ?quantum data? alone does not determine
which learner works best."

## 5. What explains the apparent benefit? - 50 seconds

"With four single-angle inputs, the circuit lies in a span of eighty-one
trigonometric terms. A classical model copies a fixed two-layer circuit with
R-squared one point zero zero zero. In a separate tuned classification
comparison, the Fourier model scores ninety-six percent against ninety-four
point five for the VQC. This does not isolate optimization as the cause: the
classical family also permits more coefficients. On circuit-made data, ZZ
encoding matches how labels were generated. On medical data its default scale
performs badly, but tuning that scale recovers much of the loss. Representation
and scale matter more here than calling a model quantum."

## 6. Real decisions and limited labels - 40 seconds

"For truck diagnosis, the cost is two thousand six hundred forty-five units
for the VQC, versus fifteen hundred ninety for the matched-input MLP. Boosting
reaches seven hundred four, but uses all features and twenty-five times more
fitting rows: it is a deployment reference. On clothing images, the QCNN has
higher average accuracy and less variability than the similarly sized CNN.
However, its advantage is uncertain across ten runs, and the MLP and SVM have
higher averages. The choice of baseline changes the conclusion."

## 7. The baseline changes the quantum headline - 25 seconds

"Three lessons: check encoding and scale; test an explicit classical equivalent
where possible; and report strong baselines with uncertainty. We demonstrated
no general quantum advantage in these small simulated experiments. That does
not rule one out elsewhere. It tells us what evidence an advantage claim must
survive. Our code, retained results, sources and AI-use disclosure are in the
repository. Thank you."

## 8. Backup - questions only

The six original hypotheses are summarized here. Distinguish initial
hypotheses from later exploratory changes. The fixed Fourier copy diagnostic
and tuned classifier comparison are separate experiments. The report contains
all seven Fashion-MNIST methods, and the repository contains every run.

## Questions to rehearse before November 30

- Why does a CNN on PCA components make a limited comparison?
- Why does the poor CNN run stay in the average?
- Why is the QCNN/CNN mean difference not conclusive after ten runs?
- Why does a Fourier family containing circuit outputs not have identical expressivity?
- Which changes followed inspection of earlier results?
- What additional inputs and training rows do the full-data truck references receive?
- What did each member actually implement, verify, or change?

Human rehearsal and presentation attendance cannot be verified by a build script.
Do two timed read-throughs. If over five minutes, shorten the wording; do not
speak faster or remove uncertainty and baseline qualifications.
