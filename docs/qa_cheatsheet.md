# Q&A cheat sheet

Draft answers to likely judge questions, each short enough to say in about 20 seconds. Numbers come from `results/hypotheses.md`. A live rehearsal has not been run yet; practise with these and then tighten them.

**1. Why not more qubits?**
The competition caps circuits at 10 qubits. Our largest runs use 8 for models and 10 for the gradient study. We also show what changes with size: gradients shrink about 4× for every 2 qubits added, so bigger circuits get harder to train.

**2. Can a laptop simulate your model? Then what is quantum about it?**
Yes, completely. At 10 qubits a laptop computes every circuit exactly. We went further and showed that a classical model with 81 sine-wave terms copies our trained circuit exactly. Nothing at this size is beyond classical reach; we studied which design choices matter before scale makes simulation impossible.

**3. Isn't the ad hoc dataset rigged?**
It is built to favour its feature map. We use it as an encoding control, not evidence of computational quantum advantage. The extended audit removes duplicate inputs, regenerates independent datasets, and exposes the same fidelity geometry through explicit classical density features at 2/3 qubits. The public application datasets determine the practical conclusions.

**4. Was the comparison really fair? Show me the tuning budget.**
Every model got 10 random tuning trials per fold, on a validation split of the training data. The search ranges are in one file, `experiments/search_spaces.py`. All models used the same folds and features. We also checked that giving the classical SVM a full grid search on D2 still leaves it at 92% and 56%, against 100% for the quantum kernel.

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
An AI coding assistant wrote most of the code and first drafts. A log of what it produced and what we changed is in the repository. [TEAM: say what you checked and changed yourselves.]

**14. What would you do with two more weeks?**
Validate on a genuinely new population or later production period, study noisy training and hardware execution, and test whether any improvement survives stronger classical representations and realistic measurement costs. The implemented extension already covers operational policies, industrial datasets, classical equivalents and simulated control drift.
