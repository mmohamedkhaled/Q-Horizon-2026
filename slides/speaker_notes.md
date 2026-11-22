# Speaker notes: five-minute talk

For `slides/presentation.pdf` (source: `slides/slides.html`). Seven timed slides total
about 4 min 35 s, leaving 25 s of slack; slide 8 is a backup for questions. Every number
below is checked against the saved results when the slides are built. Say the numbers
exactly as written. If a judge asks for more detail, `docs/qa_cheatsheet.md` has the
answers, and `report/submission.pdf` has the full tables.

Suggested split for four speakers: slides 1–2, 3–4, 5, 6–7. Every member should still
be able to explain every slide (the rubric scores this in the Q&A).

## 1. When does a quantum classifier earn its keep? (35 s)

"The challenge asks whether a quantum model can classify real data, and when it is worth
it. We answered it with an experiment. We kept the same small quantum models, at most 10
qubits on a simulator, and moved the data step by step, from medical records and real
industrial decisions, through images, to data made by a quantum circuit, and finally to
real quantum states. And for every quantum win, we asked: is there a classical model that
does the same job? We wrote six predictions down before running anything."

## 2. Encode, process, read (45 s)

"Here is our main quantum model, a variational classifier. It works in three steps.
Encode: each feature turns one qubit by an angle, so we compress the 30 medical features
to 4. Process: trainable rotations, then CNOT gates that link the qubits; training tunes
these angles, 17 numbers in all. Read: we measure one qubit, and whether its average is
above or below a threshold gives the class. We chose a shallow circuit with gates real
hardware has, and a one-qubit readout, because that keeps training gradients usable. We
also built a quantum kernel, which compares two samples by how much their quantum states
overlap and lets a classical SVM decide, and a quantum convolutional network. We tested
three ways of encoding data: angle, ZZ, which entangles the qubits, and re-uploading."

## 3. Same data, same budget, and a classical twin (30 s)

"To keep the comparison fair, every model saw the same splits and features, and
preprocessing only ever saw training data. Every model got the same tuning budget: 10
trials, judged on validation data, never on test data. We included a neural network with
as many parameters as the circuit, plus strong classical models. And we built classical
twins, which are classical models that compute the same function as a quantum one. We
also found and fixed two bugs in our own pipeline that favoured one side, and we kept
every run."

## 4. Classical wins on medical data, quantum on circuit-made data (50 s)

"Here are the core results, each the mean of 15 runs. On the medical data, classical
models reach 96%. The quantum kernel ties them, and the trained circuit is slightly
behind. On the circuit-made data, the picture flips: the quantum kernel gets 100%, the
best classical kernel 83.3%, and with three features the classical models fall to chance.
And on real quantum states, plain measurements fed to logistic regression did just as
well as our quantum network. Three of our six predictions held, one half held, and two
failed; they are on the backup slide."

## 5. Each quantum win had a classical explanation (50 s)

"Why? First, our angle-encoded circuit is mathematically a weighted sum of 81 sine waves
of its inputs. So we built a classical model on those 81 terms. It copies the trained
circuit exactly, R-squared 1.000, and trained on its own it scores 96.0% against the
circuit's 94.5%. Second, the encoding decides everything. ZZ encoding wins the
circuit-made data because those labels were made by a ZZ circuit, but on medical data it
drops the circuit to 65.2%. And when we gave a classical model the same features of those
quantum states, it also reached 100%. So the win is matched geometry, not quantum power.
Third, on quantum states the phase shows up in simple local measurements. Near the
transition, classical measurements reach 90.9% and our quantum network 58.5%."

## 6. Real decisions and few-label images: the baseline decides (40 s)

"Does any of this change in practice? We used three real decisions. For trucks, where
missing a fault costs 50 times more than an unnecessary check, the quantum classifier
costs 2,645 units per 1,000 trucks. A same-size neural network costs 1,590 and boosting
on all features 704. In manufacturing, no model reliably beats random inspection. On
images with few labels, our quantum convolutional network beats a same-size classical
CNN on average, though the uncertainty intervals include zero. But it loses to every
other classical model. Which baseline you pick decides the headline."

## 7. Quantum helped only where the encoding matched the data (25 s)

"So, three lessons. The encoding is the key design choice. Every quantum win should be
tested against a classical twin; at this size one always existed. And the baseline decides
the headline. Our honest answer: no quantum advantage at 10 qubits on these data. What we
built is a reproducible test of when a quantum model earns its keep. Everything is in our
repository. Thank you."

## 8. Backup: six predictions

Use only if asked. H1, H2 and H5 held; H3 half held (ZZ also mattered on medical data);
H4 (depth hurts) and H6 (quantum needs fewer copies) failed. Limits: simulators only,
at most 10 qubits, small datasets, noise applied only at test time, D2 and D3 generated,
Fashion-MNIST exploratory.
