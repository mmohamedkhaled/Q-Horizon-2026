# Q&A cheat sheet

Draft answers to likely judge questions, each short enough to say in about 20 seconds. Numbers come from `results/hypotheses.md`, `report/application_results.md` and `results/fashion_repeats/`. A live rehearsal has not been run yet; practise with these and then tighten them.

**1. Why not more qubits?**
The competition caps circuits at 10 qubits. Our largest runs use 8 for models and 10 for the gradient study. We also show what changes with size: gradients shrink about 4× for every 2 qubits added, so bigger circuits get harder to train.

**2. Can a laptop simulate your model? Then what is quantum about it?**
Yes. These small circuits can be simulated on a laptop to numerical precision. We went further and showed that a classical model with 81 sine-wave terms copies our trained circuit exactly. Nothing at this size is beyond classical reach; we studied which design choices matter before scale makes simulation impossible.

**3. Isn't the ad hoc dataset rigged?**
It is built to favour its feature map. We use it as an encoding control, not evidence of computational quantum advantage. The extended audit removes duplicate inputs, regenerates independent datasets, and exposes the same fidelity geometry through explicit classical density features at 2/3 qubits. The public application datasets determine the practical conclusions.

**4. Was the comparison really fair? Show me the tuning budget.**
Tuned core/application comparisons use 10 validation candidates; Fashion uses 3, and D3 uses fixed configurations. Later model-development changes followed initial results, so the full study is exploratory. The search ranges are in one file, `experiments/search_spaces.py`. All models used the same folds and features. We also checked that giving the classical SVM a full grid search on D2 still leaves it at 92% and 56%, against 100% for the quantum kernel.

**5. What would change on real hardware?**
We cannot infer a specific machine's accuracy from these simulations. The original illustrative block-noise model and 1,024-shot evaluation lost at most 0.7 points. It applies depolarization after blocks, not after every compiled gate. Training remained exact. Hardware training measurements, compilation and latency would require a separate study; our new resource counts are estimates, not measured execution times.

**6. Why not QBoost or annealing?**
It was our first idea, and we ran it as a bonus. With 10 qubits there are only 1,024 possible teams, so brute force is exact and instant. QAOA found the best team 21 to 28% of the time per try, simulated annealing 80%. It also has no data encoding, which the Gold tier asks us to study.

**7. Which result surprised you most?**
Two. The ZZ encoding, which gives 100% on D2, drops medical-data accuracy from 94.5% to 65% at the default input scale (letting it tune the input scale brings it back to 91%). And on quantum states, a logistic regression on measurement results matched our quantum network at every budget.

**8. Why does the VQC lose to the quantum kernel on the same data?**
Both use the same encoding, but the kernel hands the decision to an SVM, whose training has one best solution. The VQC must train its own angles on a bumpy loss surface. In our first version about 3 points of its gap were just a misplaced decision threshold; tuning the threshold, loss and class weights closed most of it (94.5% vs 95.9%).

**9. What exactly is the "Fourier" argument?**
Each feature enters through one rotation, which can only contribute a constant, a sine or a cosine. Four features give 3⁴ = 81 combinations. The circuit's output is a weighted sum of those, and its trainable gates only set the weights. This follows Schuld, Sweke and Meyer (2021).

**10. So when could a quantum classifier win?**
A useful quantum encoding would have to improve a real decision while resisting strong classical equivalents and accounting for data access and hardware cost. D2 does not establish that: it is small enough for explicit classical simulation. Millions of Fourier terms also do not establish hardness, because the full basis has an efficiently computable implicit kernel.

**11. Why did the quantum network not win on quantum data?**
The phase of our spin chain shows up in simple local measurements. A classical model reads 8 bits from each copy of the state; our network reads one. An advantage should appear only for properties that simple measurements cannot reveal.

**12. Two predictions failed. Doesn't that weaken the project?**
We think it strengthens it. We wrote the predictions down first so that we could be wrong. Depth did not hurt up to 4 layers, and quantum data did not favour the quantum model. Both failures taught us something we could explain.

**13. How did you use AI?**
We used two coding assistants and logged every stage in `docs/ai_usage_log.md`. Claude Code helped design the core study and wrote original code and drafts. Codex built applications, audits and Fashion-MNIST and reviewed the final submission. Selected headline numbers are checked automatically; other claims require review. Add the team's truthful human-review statement from the metadata and be ready to explain any file the judges point at.

**14. What would you do with two more weeks?**
Validate on a genuinely new population or later production period, study noisy training and hardware execution, and test whether any improvement survives stronger classical representations and realistic measurement costs. The implemented extension already covers operational policies, industrial datasets, classical equivalents and simulated control drift.

**15. Your QCNN beat the CNN on Fashion-MNIST. Isn't that a quantum advantage?**
No. It beat a same-size CNN on average (90.2% vs 87.0% at 50 images, 94.1% vs 92.1% at 200, 93.4% vs 90.7% at 1,000) and won 6 or 7 of 10 paired runs. But the paired 95% intervals across runs include zero at every budget. A same-size MLP, logistic regression and an RBF SVM on the same 8 inputs beat both. We also expanded that study after seeing a 3-run pilot, so it is exploratory.

**16. The VQC caught the most failures in manufacturing. Why not lead with that?**
Because this study does not establish a reliable improvement; that is not proof the true difference is zero. At 10% inspection, the VQC caught 11.1% of failures. The matched MLP caught 13.9% and all-feature boosting 9.7%. Random inspection would catch about 10%. Every paired interval against the VQC includes zero. The observed lift over random inspection is weak, and comparisons against VQC include zero. That is not a direct, general proof of equivalence to chance.

**17. Why add real decisions at all if quantum lost?**
Accuracy alone hides what matters in practice: a recall target, a fixed inspection capacity, or a cost where missing a truck fault is 50 times worse than an extra check. These policies were fixed in advance and tuned on separate calibration data. Under them, the VQC beat the PCA-input logistic regression and SVM on truck cost. The matched-input MLP cost 40% less. Boosting cost 73% less but also used all features and 25 times more fitting rows, so that is a deployment reference, not an isolated model comparison.

**18. How do we know the numbers in your report are right?**
`build_submission.py` recomputes selected headline figures from saved outputs and checks their expected text in the HTML. It checks image assets and PDF page counts too. It is not an automatic proof of every sentence, figure or speaker note; a separate claims review is necessary. A test runs the same check. Every model run is saved, including the ones quantum lost, and first-version results before our fixes are kept in `results/before_fixes/`.

**19. Is your quantum kernel any different from a classical kernel?**
With angle encoding, its value is a product of cos² terms. That is exactly the first-frequency Fourier kernel, which a laptop computes in a few operations per pair. In the applications the two give identical decisions. The ZZ kernel on D2 is also matched by classical density features at 2 or 3 qubits.


**20. Is the MLP exactly matched to the tuned VQC size?**
No. Its 19 parameters target the nominal two-layer, 17-parameter MSE VQC. Tuned four-input headline VQCs use 17 to 26 parameters because depth and loss vary. In Fashion the comparison is tighter: CNN 44, QCNN 45 and MLP 41 parameters. Equal size alone never establishes equal flexibility or training cost.

**21. Are the Fourier model and VQC equally expressive?**
No. The Fourier span contains the VQC functions; the quantum circuit can realize only constrained coefficients. Copying a fixed model and independently training a classifier are separate experiments. Their accuracy difference cannot identify optimization as the sole explanation.

**22. Did the same protocol stay frozen from the beginning?**
No. The initial hypotheses are retained, but later loss, threshold and scale changes were motivated by observed results. Candidate selection stays inside each training partition; that does not make the whole development process independent of test outcomes. We disclose this as an exploratory study.

**23. Why does accuracy not rise from 200 to 1,000 images?**
Training is fixed at 200 updates of 25 images. With 160 fitting images that is about 31 sample presentations per fitting image; with 800, about 6.25. PCA, selection and initialization also change. The saved histories show weak training in some runs and selection instability, but do not identify a single cause. No extra training was run to improve the headline. See `docs/fashion_training_review.md`.

**24. What remains unknown without hardware?**
Hardware noise, compilation depth, measurement budgets, latency and end-to-end runtime. An ideal simulator can still compare predictions for the same small circuit. Hardware would not automatically make our current classifier more accurate than its ideal simulation.
