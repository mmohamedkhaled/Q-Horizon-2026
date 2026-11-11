"""Bonus: QBoost, quantum as an optimizer instead of as the model.

Part A  accuracy on D1 (8 PCA features) under the shared protocol, equal tuning
        budget: QBoost team (exact optimum) vs AdaBoost on the same 10 stumps,
        vs all stumps voting, vs the best single stump, vs scikit-learn AdaBoost
        (which is free to grow its own 10 stumps).
Part B  how often each solver finds the exact optimum of the same QUBO:
        brute force, simulated annealing, QAOA with p = 1, 2, 3.
Part C  the size fee lambda vs team size and test accuracy.

    python -m experiments.bonus_qboost [--quick]
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold

from data import load_d1, make_preprocessor
from evaluate import evaluate, summarize
from experiments.common import Settings
from qboost import (StumpEnsemble, all_teams, build_qubo, energies, solve_qaoa, solve_sa,
                    stump_outputs, train_stumps)

N_COMPONENTS = 8
N_STUMPS = 10
LAM_FIXED = 0.05


def part_a(X, y, s: Settings) -> pd.DataFrame:
    models = {
        "qboost_brute": (lambda seed: StumpEnsemble("qboost", seed=seed),
                         {"lam": uniform(0.0, 0.15)}),
        "adaboost_same_pool": (lambda seed: StumpEnsemble("adaboost", seed=seed),
                               {"n_rounds": [3, 5, 10, 20, 40]}),
        "adaboost_sklearn": (lambda seed: AdaBoostClassifier(n_estimators=N_STUMPS,
                                                             random_state=seed),
                             {"learning_rate": loguniform(0.1, 2.0)}),
        "all_stumps_vote": (lambda seed: StumpEnsemble("all", seed=seed), None),
        "best_single_stump": (lambda seed: StumpEnsemble("best", seed=seed), None),
    }
    frames = []
    for name, (factory, space) in models.items():
        frames.append(evaluate(factory, X, y, name=name, dataset="D1", n_components=N_COMPONENTS,
                               seeds=s.seeds, n_splits=s.n_splits, param_space=space,
                               n_trials=s.n_trials))
        print(f"  A {name} done", flush=True)
    return pd.concat(frames, ignore_index=True)


def part_b(X, y, s: Settings) -> pd.DataFrame:
    """Solver comparison on the training folds of seed 0 (one QUBO per fold)."""
    rows = []
    sa_runs = 20 if s.quick else 200
    qaoa_steps = 20 if s.quick else 150
    skf = StratifiedKFold(n_splits=s.n_splits, shuffle=True, random_state=0)
    for fold, (tr, _) in enumerate(skf.split(X, y)):
        Z = make_preprocessor(N_COMPONENTS).fit_transform(X[tr])
        H = stump_outputs(train_stumps(Z, y[tr].astype(float), N_STUMPS, seed=0), Z)
        Q = build_qubo(H, y[tr].astype(float), LAM_FIXED)
        E = energies(Q)
        best = int(np.argmin(E))
        base = {"fold": fold, "lam": LAM_FIXED, "team_size_opt": int(all_teams(N_STUMPS)[best].sum())}

        rows.append({**base, "solver": "brute_force", "p_opt_per_try": 1.0,
                     "energy_evals_per_try": 2 ** N_STUMPS, "approx_ratio": 1.0})
        rows.append({**base, "solver": "random_guess", "p_opt_per_try": 1 / 2 ** N_STUMPS,
                     "energy_evals_per_try": 1,
                     "approx_ratio": (E.mean() - E.max()) / (E.min() - E.max())})

        rng = np.random.default_rng(fold)
        sols = [solve_sa(Q, rng) for _ in range(sa_runs)]
        e_sa = np.array([w @ Q @ w for w in sols])
        rows.append({**base, "solver": "simulated_annealing",
                     "p_opt_per_try": float(np.mean(np.isclose(e_sa, E.min()))),
                     "energy_evals_per_try": 20 * N_STUMPS,
                     "approx_ratio": (e_sa.mean() - E.max()) / (E.min() - E.max())})

        for p in (1,) if s.quick else (1, 2, 3):
            probs = solve_qaoa(Q, p=p, steps=qaoa_steps, seed=fold)
            rows.append({**base, "solver": f"qaoa_p{p}", "p_opt_per_try": float(probs[best]),
                         "energy_evals_per_try": np.nan,
                         "approx_ratio": (probs @ E - E.max()) / (E.min() - E.max()),
                         "top_team_is_opt": bool(np.argmax(probs) == best)})
        print(f"  B fold {fold} done", flush=True)
    df = pd.DataFrame(rows)
    df["p_opt_in_100_tries"] = 1.0 - (1.0 - df["p_opt_per_try"]) ** 100
    return df


def part_c(X, y, s: Settings) -> pd.DataFrame:
    frames = []
    for lam in (0.0, 0.08) if s.quick else np.round(np.linspace(0.0, 0.16, 9), 3):
        df = evaluate(lambda seed, lam=lam: StumpEnsemble("qboost", lam=lam, seed=seed), X, y,
                      name="qboost_brute", dataset="D1", n_components=N_COMPONENTS,
                      seeds=s.seeds, n_splits=s.n_splits)
        df["lam"] = lam
        frames.append(df.rename(columns={"n_params": "team_size"}))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    X, y = load_d1()

    a = part_a(X, y, s)
    a.to_csv(s.out("bonus_qboost"), index=False)
    print("\n" + summarize(a).rename(columns={"n_params": "team_size"}).to_string(index=False))

    b = part_b(X, y, s)
    b.to_csv(s.out("bonus_qboost_solvers"), index=False)
    print("\n" + b.groupby("solver")[["p_opt_per_try", "p_opt_in_100_tries", "approx_ratio"]]
          .mean().round(4).to_string())

    c = part_c(X, y, s)
    c.to_csv(s.out("bonus_qboost_lambda"), index=False)
    print("\n" + c.groupby("lam")[["team_size", "accuracy"]].mean().round(3).to_string())
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
