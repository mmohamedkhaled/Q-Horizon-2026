# Bonus: QBoost, quantum as an optimizer

**Takeaway.** With 10 weak classifiers there are only 1,024 possible teams, so checking every team is exact and instant, and this experiment cannot show a quantum speed advantage. QAOA did find the best team far more often than chance (21% to 28% per try against 0.1%), but simulated annealing found it 80% of the time per run, and brute force always does. The QBoost team did not beat the best single stump on our data (88.5% vs 90.2%), because one feature dominates the pool; choosing members still mattered a lot, since letting all 10 stumps vote scored only 69%.

## What it is

QBoost (Neven et al., 2008) uses a quantum computer to pick a team, not to classify. Each qubit answers one yes/no question: is stump *i* on the team? Prediction is an ordinary majority vote. The energy that scores a team, the QUBO matrix, and the tie-break rule are documented at the top of [`qboost.py`](../qboost.py).

## Setup

- **Data:** D1 reduced to 8 PCA features, through the shared protocol (5-fold × 3 seeds).
- **Pool:** 10 decision stumps, each trained on a bootstrap sample and one randomly chosen feature.
- **Tuning:** 10 random trials each for λ (QBoost), the number of rounds (AdaBoost on the same pool) and the learning rate (scikit-learn AdaBoost).

## Results

Accuracy, from `results/bonus_qboost.csv`:

| Method | Accuracy | Typical team size |
| --- | --- | --- |
| scikit-learn AdaBoost (grows its own 10 stumps) | 0.927 ± 0.023 | 10 |
| AdaBoost restricted to the same pool | 0.902 ± 0.059 | 3 |
| Best single stump | 0.902 ± 0.059 | 1 |
| QBoost team (exact optimum) | 0.885 ± 0.068 | 2 |
| All 10 stumps vote | 0.692 ± 0.045 | 10 |

Chance of finding the exact best team, on five QUBOs with λ = 0.05, from `results/bonus_qboost_solvers.csv`:

| Solver | Per try | Within 100 tries |
| --- | --- | --- |
| Check all 1,024 teams | 100% | 100% |
| Simulated annealing (one short run) | 80.5% | 100% |
| QAOA, 3 layers (one measurement) | 28.5% | 100% |
| QAOA, 2 layers | 22.7% | 99.7% |
| QAOA, 1 layer | 20.7% | 94.9% |
| Random guess | 0.1% | 9.3% |

The size fee λ works as intended (`results/bonus_qboost_lambda.csv`): raising it from 0 to 0.16 shrinks the average team from 6.1 stumps to 1.0, and test accuracy rises from 80% to 90% as weak members are dropped.

## Why the team did not win

A voting team beats its best member only when members make different mistakes. Here, the first PCA feature carries most of the signal, so a stump on that feature is right about 90% of the time and the stumps on other features are close to guessing. Adding weak, uncorrelated voters to one strong voter dilutes it. The QUBO's fixed 1/N scaling also pushes toward teams whose total vote is large, which is not the same as being accurate.

## Where this could matter

The search space doubles with every extra classifier. At 50 classifiers there are about 10¹⁵ teams and brute force is no longer possible, which is the regime QBoost was designed for. That is far beyond the 10-qubit cap of this competition, and even there, classical heuristics such as simulated annealing are strong competitors.
