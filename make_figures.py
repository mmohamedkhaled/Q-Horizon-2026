"""Draw every figure for the report and slides from results/*.csv.

No training happens here. Each function reads CSVs, draws one figure, and
saves it to figures/ as PNG and PDF. A figure is skipped (with a message) if
its CSV does not exist yet.

    python make_figures.py

Colour rules (validated for colour-blind safety with the palette checker):
quantum models use cool colours, classical models warm colours, and every
model keeps the same colour and marker in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# ---- style ----------------------------------------------------------------- #
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")
BLUE_RAMP = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ORDINAL3 = ["#86b6ef", "#2a78d6", "#104281"]  # light -> dark, for ordered steps

# model -> (label, colour, marker, line style)
STYLE = {
    "vqc": ("VQC (quantum)", BLUE, "o", "-"),
    "qkernel": ("Quantum kernel SVM", AQUA, "s", "-"),
    "logistic_regression": ("Logistic regression", ORANGE, "^", "--"),
    "svm_rbf": ("SVM, RBF kernel", YELLOW, "D", "--"),
    "mlp_matched": ("MLP, matched size", MAGENTA, "v", "--"),
    "fourier": ("Fourier-feature model (classical)", GREEN, "P", "--"),
    "qcnn": ("QCNN (quantum)", VIOLET, "o", "-"),
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 11, "font.family": "DejaVu Sans",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2.0, "lines.markersize": 7,
    "legend.frameon": False, "legend.fontsize": 10,
    "figure.dpi": 110, "savefig.dpi": 220,
})


def read(name: str) -> pd.DataFrame | None:
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        print(f"  (skipped: results/{name}.csv not found)")
        return None
    df = pd.read_csv(path)
    if "test_set" in df.columns and name != "stretch_d3":
        df = df[df["test_set"].isna() | (df["test_set"] == "cv_fold")]
    return df


def titled(fig, title: str, subtitle: str = "") -> None:
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.915, subtitle, ha="left", va="top", fontsize=10, color=INK2)


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  wrote figures/{name}.png and .pdf")


def family(model: str) -> str:
    """'vqc_zz' -> 'vqc', 'qkernel_angle' -> 'qkernel'; classical names unchanged."""
    for key in ("vqc", "qkernel", "fourier"):
        if model.startswith(key):
            return key
    return model


def mean_std(df, keys, col="accuracy"):
    return df.groupby(keys)[col].agg(["mean", "std"]).reset_index()


# ---- 1. headline grid ------------------------------------------------------ #
def fig_headline(title: str, subtitle: str) -> None:
    d1, d2 = read("silver_d1"), read("silver_d2")
    if d1 is None or d2 is None:
        return
    df = pd.concat([d1, d2[d2["model"] != "qkernel_angle"]], ignore_index=True)
    df["family"] = df["model"].map(family)
    stats = mean_std(df, ["dataset", "n_features", "family"])
    rows = [("D1", 4, "D1 medical data\n4 features"), ("D1", 8, "D1 medical data\n8 features"),
            ("D2", 2, "D2 quantum-structured\n2 features"), ("D2", 3, "D2 quantum-structured\n3 features")]
    cols = ["logistic_regression", "svm_rbf", "mlp_matched", "vqc", "qkernel"]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    fig.subplots_adjust(top=0.71, left=0.2)
    grid = np.full((len(rows), len(cols)), np.nan)
    for r, (ds, nf, _) in enumerate(rows):
        for c, fam in enumerate(cols):
            hit = stats[(stats.dataset == ds) & (stats.n_features == nf) & (stats.family == fam)]
            if len(hit):
                grid[r, c] = hit["mean"].iloc[0]
                sd = hit["std"].iloc[0]
                dark = grid[r, c] > 0.8
                ax.text(c, r - 0.08, f"{grid[r, c]:.0%}", ha="center", va="center", fontsize=15,
                        fontweight="bold", color="white" if dark else INK)
                ax.text(c, r + 0.24, f"± {sd * 100:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if dark else INK2)
    ax.imshow(grid, cmap=cmap, vmin=0.45, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), ["Logistic\nregression", "SVM\n(RBF kernel)", "MLP\n(matched size)",
                                     "VQC", "Quantum\nkernel SVM"])
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    ax.axvline(2.5, color=SURFACE, linewidth=7)
    fig.text(0.2, -0.04, "Mean test accuracy ± std over 5-fold cross-validation × 3 seeds; every model tuned "
             "with the same budget.\nQuantum models use angle encoding on D1 and ZZ encoding on D2. "
             "Chance level is 50% on D2.\nColumns 1 to 3 are classical models; columns 4 and 5 are quantum models.", fontsize=8.5, color=INK2, va="bottom")
    titled(fig, title)  # two-line title, so the subtitle sits lower than in the other figures
    fig.text(0.012, 0.882, subtitle, ha="left", va="top", fontsize=10, color=INK2)
    save(fig, "fig1_headline_grid")


# ---- 2. learning curves ---------------------------------------------------- #
def fig_learning_curves(title: str, subtitle: str) -> None:
    d1, d2 = read("learning_curve_d1"), read("learning_curve_d2")
    if d1 is None or d2 is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.24, wspace=0.08)
    for ax, df, name in ((axes[0], d1, "D1 medical data (4 features)"),
                         (axes[1], d2[d2["model"] != "qkernel_angle"],
                          "D2 quantum-structured data (2 features)")):
        stats = mean_std(df, ["model", "train_size"])
        for model in ("logistic_regression", "svm_rbf", "mlp_matched", "vqc", "qkernel"):
            sub = stats[stats.model.map(family) == model]
            label, color, marker, ls = STYLE[model]
            ax.fill_between(sub.train_size, sub["mean"] - sub["std"], sub["mean"] + sub["std"],
                            color=color, alpha=0.10, linewidth=0)
            ax.plot(sub.train_size, sub["mean"], color=color, marker=marker, linestyle=ls,
                    label=label, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xscale("log")
        ax.set_xticks(sorted(df.train_size.unique()), [str(v) for v in sorted(df.train_size.unique())])
        ax.minorticks_off()
        ax.set_xlabel("Training samples")
        ax.set_title(name, fontsize=11, color=INK2, loc="left")
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_ylim(0.4, 1.02)
    axes[0].text(axes[0].get_xlim()[0], 0.488, " chance", ha="left", va="top", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, handlelength=2.6,
               columnspacing=1.4)
    titled(fig, title, subtitle)
    save(fig, "fig2_learning_curves")


# ---- 3. encodings ---------------------------------------------------------- #
def fig_encodings(title: str, subtitle: str) -> None:
    df = read("gold_encodings")
    s1, s2 = read("silver_d1"), read("silver_d2")
    if df is None:
        return
    stats = mean_std(df, ["dataset", "model"])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    fig.subplots_adjust(top=0.76, bottom=0.2, wspace=0.08)
    encs = [("angle", "Angle"), ("zz", "ZZ"), ("reupload", "Re-upload")]
    for ax, ds, name, silver, nf in ((axes[0], "D1", "D1 medical data, 4 qubits", s1, 4),
                                     (axes[1], "D2", "D2 quantum-structured data, 2 qubits", s2, 2)):
        for k, (fam, offset) in enumerate((("vqc", -0.2), ("qkernel", 0.2))):
            label, color, _, _ = STYLE[fam]
            xs, means, stds = [], [], []
            for i, (enc, _) in enumerate(encs):
                hit = stats[(stats.dataset == ds) & (stats.model == f"{fam}_{enc}")]
                if len(hit):
                    xs.append(i + offset)
                    means.append(hit["mean"].iloc[0])
                    stds.append(hit["std"].iloc[0])
            ax.bar(xs, means, width=0.36, color=color, edgecolor=SURFACE, linewidth=2, label=label)
            ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2.5)
            for x, m, sd in zip(xs, means, stds):
                ax.text(x, m + sd + 0.015, f"{m:.0%}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.text(2.2, 0.03, "kernel:\nn/a", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        if silver is not None:
            cl = silver[silver.model.isin(["logistic_regression", "svm_rbf", "mlp_matched"])
                        & (silver.n_features == nf)]
            best = cl.groupby("model").accuracy.mean().max()
            ax.axhline(best, color=INK2, linewidth=1.2, linestyle="--", label="Best classical model")
            name = f"{name}\nbest classical model: {best:.0%}"
        ax.set_xticks(range(3), [e[1] for e in encs])
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(name, fontsize=11, color=INK2, loc="left")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10)
    titled(fig, title, subtitle)
    save(fig, "fig3_encodings")


# ---- 4. depth and gradients ------------------------------------------------ #
def fig_depth_gradients(title: str, subtitle: str) -> None:
    depth, grads = read("gold_depth"), read("gradients")
    if depth is None or grads is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    fig.subplots_adjust(top=0.76, bottom=0.16, wspace=0.28)

    ax = axes[0]
    stats = mean_std(depth[depth.dataset == "D1"], ["entanglement", "n_layers"])
    for (ent, label), color, marker in zip((("none", "No entanglement"), ("linear", "Linear chain"),
                                            ("ring", "Ring")), ORDINAL3, ("o", "s", "D")):
        sub = stats[stats.entanglement == ent]
        ax.plot(sub.n_layers, sub["mean"], color=color, marker=marker, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Trainable layers (circuit depth)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("VQC on D1, 4 qubits (mean of 15 runs; std about 4 points)", fontsize=11, color=INK2, loc="left")
    ax.legend(loc="lower right", title="CNOT pattern", title_fontsize=9.5)

    ax = axes[1]
    if "init" not in grads.columns:
        grads = grads.assign(init="uniform")
    g = grads[(grads.n_layers == 2) & (grads.readout == "local")]
    for init, label, color, marker in (("uniform", "Random start (any angle)", ORDINAL3[0], "o"),
                                       ("small", "Small-angle start (ours)", ORDINAL3[2], "D")):
        sub = g[g.init == init].sort_values("n_qubits")
        if len(sub):
            ax.plot(sub.n_qubits, sub.grad_var, color=color, marker=marker, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(g.n_qubits.unique()))
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Gradient variance (log scale)")
    ax.set_title("Gradient size at depth 2", fontsize=11, color=INK2, loc="left")
    ax.legend(loc="lower left")
    titled(fig, title, subtitle)
    save(fig, "fig4_depth_gradients")


# ---- 5. Fourier check ------------------------------------------------------ #
def fig_fourier(title: str, subtitle: str) -> None:
    acc, copy, enc = read("gold_fourier_accuracy"), read("gold_fourier_copy"), read("gold_encodings")
    if acc is None or copy is None or enc is None:
        return
    both = pd.concat([acc, enc], ignore_index=True)
    stats = mean_std(both, ["dataset", "model"])
    # The bar panel holds 4 pairs of labelled bars, so it gets the wider share.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), gridspec_kw={"width_ratios": (1.45, 1)})
    fig.subplots_adjust(top=0.76, bottom=0.3, wspace=0.55)

    ax = axes[0]
    groups = [("D1", "angle", "D1\nangle"), ("D1", "reupload", "D1\nre-upload"),
              ("D2", "angle", "D2\nangle"), ("D2", "reupload", "D2\nre-upload")]
    for fam, offset in (("vqc", -0.2), ("fourier", 0.2)):
        label, color, _, _ = STYLE[fam]
        means, stds = [], []
        for ds, e, _ in groups:
            hit = stats[(stats.dataset == ds) & (stats.model == f"{fam}_{e}")]
            means.append(hit["mean"].iloc[0] if len(hit) else np.nan)
            stds.append(hit["std"].iloc[0] if len(hit) else 0)
        xs = np.arange(len(groups)) + offset
        ax.bar(xs, means, width=0.36, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2.5)
        for x, m, sd in zip(xs, means, stds):
            ax.text(x, m + sd + 0.015, f"{m:.0%}", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Test accuracy")
    ax.set_title("Same task, quantum vs its classical twin", fontsize=11, color=INK2, loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=1, fontsize=9.5)

    ax = axes[1]
    c = copy.groupby(["dataset", "encoding", "n_layers", "n_fourier_features"]).r2_test.agg(
        ["mean", "std"]).reset_index()
    labels = [f"{r.dataset} {'angle' if r.encoding == 'angle' else 're-upload ×' + str(r.n_layers)}\n"
              f"{r.n_fourier_features:,} terms" for r in c.itertuples()]
    ax.barh(range(len(c)), c["mean"], height=0.55, color=GREEN, edgecolor=SURFACE, linewidth=2)
    for i, r in enumerate(c.itertuples()):
        ax.text(min(r.mean, 1.0) - 0.02, i, f"R² = {r.mean:.3f}", ha="right", va="center",
                fontsize=9.5, color="white", fontweight="bold")
    ax.set_yticks(range(len(c)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("How well the classical copy reproduces the\ntrained VQC on unseen data (R², 1 = exact)")
    ax.set_title("Copying the quantum model", fontsize=11, color=INK2, loc="left")
    titled(fig, title, subtitle)
    save(fig, "fig5_fourier_check")


# ---- 6. noise -------------------------------------------------------------- #
def fig_noise(title: str, subtitle: str) -> None:
    df = read("gold_noise")
    if df is None:
        return
    stats = mean_std(df, ["dataset", "model", "eval_mode"])
    groups = [("D1", "vqc_angle", "VQC\nD1"), ("D1", "qkernel_angle", "Quantum kernel\nD1"),
              ("D2", "vqc_zz", "VQC\nD2"), ("D2", "qkernel_zz", "Quantum kernel\nD2")]
    modes = [("exact", "Ideal simulator"), ("shots", "1,024 shots"), ("noisy", "Noise model + 1,024 shots")]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    fig.subplots_adjust(top=0.76, bottom=0.24)
    for k, ((mode, label), color) in enumerate(zip(modes, ORDINAL3)):
        means, stds = [], []
        for ds, model, _ in groups:
            hit = stats[(stats.dataset == ds) & (stats.model == model) & (stats.eval_mode == mode)]
            means.append(hit["mean"].iloc[0] if len(hit) else np.nan)
            stds.append(hit["std"].iloc[0] if len(hit) else 0)
        xs = np.arange(len(groups)) + (k - 1) * 0.26
        ax.bar(xs, means, width=0.24, color=color, edgecolor=SURFACE, linewidth=2, label=label)
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        for x, m, sd in zip(xs, means, stds):
            ax.text(x, m + sd + 0.012, f"{m * 100:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set_ylim(0.5, 1.08)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_ylabel("Test accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=9.5)
    titled(fig, title, subtitle)
    save(fig, "fig6_noise")


# ---- 7. D3: accuracy vs copies --------------------------------------------- #
def fig_d3(title: str, subtitle: str) -> None:
    df = read("stretch_d3")
    if df is None:
        return
    df = df[np.isfinite(df.n_copies)]
    series = [("qcnn", "QCNN (quantum, 1 bit per copy)", VIOLET, "o", "-"),
              ("classical_physics_logreg", "Classical, physics features", ORANGE, "^", "--"),
              ("classical_histogram_logreg", "Classical, raw outcome counts", YELLOW, "D", "--")]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.24, wspace=0.08)
    for ax, test_set, name in ((axes[0], "cv_fold", "Clear cases (|h − 1| > 0.1)"),
                               (axes[1], "critical", "Hard cases near the transition (|h − 1| < 0.1)")):
        stats = mean_std(df[df.test_set == test_set], ["model", "n_copies"])
        for model, label, color, marker, ls in series:
            sub = stats[stats.model == model]
            ax.fill_between(sub.n_copies, sub["mean"] - sub["std"], sub["mean"] + sub["std"],
                            color=color, alpha=0.10, linewidth=0)
            ax.plot(sub.n_copies, sub["mean"], color=color, marker=marker, linestyle=ls, label=label,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xscale("log", base=2)
        ticks = sorted(df.n_copies.unique())
        ax.set_xticks(ticks, [f"{int(t):,}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Copies of each unknown quantum state")
        ax.set_title(name, fontsize=11, color=INK2, loc="left")
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_ylim(0.4, 1.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5, handlelength=2.6)
    titled(fig, title, subtitle)
    save(fig, "fig7_d3_copies")


# ---- 8. circuit diagram ---------------------------------------------------- #
def fig_circuit() -> None:
    import pennylane as qml

    from models_quantum import angle_encoding, ansatz_layer

    n, layers = 4, 2
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x, weights):
        angle_encoding(x, range(n))
        for layer in range(layers):
            qml.Barrier(wires=range(n))
            ansatz_layer(weights[layer], list(range(n)), "ring")
        return qml.expval(qml.PauliZ(0))

    with plt.rc_context({"axes.grid": False}):
        fig, ax = qml.draw_mpl(circuit, decimals=None, style="black_white")(
            np.zeros(n), np.zeros((layers, n, 2)))
    fig.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.suptitle("Our VQC: encode 4 features, 2 trainable layers, measure one qubit",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    save(fig, "fig8_circuit")


# ---- 9. bonus: QBoost ------------------------------------------------------ #
def fig_qboost(title: str, subtitle: str) -> None:
    solvers, lam = read("bonus_qboost_solvers"), read("bonus_qboost_lambda")
    if solvers is None or lam is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    fig.subplots_adjust(top=0.76, bottom=0.17, wspace=0.3)

    ax = axes[0]
    order = [("random_guess", "Random guess"), ("qaoa_p1", "QAOA, 1 layer"), ("qaoa_p2", "QAOA, 2 layers"),
             ("qaoa_p3", "QAOA, 3 layers"), ("simulated_annealing", "Simulated annealing"),
             ("brute_force", "Check all 1,024")]
    p = solvers.groupby("solver").p_opt_per_try.mean()
    vals = [p.get(k, np.nan) for k, _ in order]
    colors = [MUTED, BLUE, BLUE, BLUE, ORANGE, ORANGE]
    ax.barh(range(len(order)), vals, height=0.55, color=colors, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, f"{v:.1%}" if v < 0.995 else "100%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(order)), [o[1] for o in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Chance that one try returns the best team")
    ax.set_title("Finding the best team of 10 stumps", fontsize=11, color=INK2, loc="left")
    ax.text(0.99, 0.02, "blue = quantum, orange = classical", transform=ax.transAxes, ha="right",
            fontsize=8.5, color=INK2)

    ax = axes[1]
    s = lam.groupby("lam")[["team_size", "accuracy"]].mean().reset_index()
    ax.plot(s.team_size, s.accuracy, color=BLUE, marker="o", markeredgecolor=SURFACE, markeredgewidth=1.2)
    for r in (s.iloc[0], s.iloc[-1]):
        ax.annotate(f"λ = {r.lam:g}", (r.team_size, r.accuracy), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9, color=INK2)
    ax.set_xlabel("Average team size (stumps selected)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("A bigger size fee λ gives smaller teams", fontsize=11, color=INK2, loc="left")
    titled(fig, title, subtitle)
    save(fig, "fig9_bonus_qboost")


# Titles state the finding. They were written from the results in results/*.csv;
# re-check them against results/hypotheses.md if the experiments are re-run.
TITLES = {
    "headline": ("Classical models match or exceed quantum ones on medical data;\nZZ models lead on circuit generated data",
                 "Test accuracy of every core model on two datasets.\n"
                 "A classical model with density features also reaches 100% on D2 (not shown)"),
    "learning": ("More data does not close the gap in either direction",
                 "Test accuracy against training-set size, default settings for every model"),
    "encodings": ("The encoding decides the result, and the best one depends on the data",
                  "Same quantum models, three ways of loading the data. D1 ZZ bars use a tuned input scale"),
    "depth": ("Deeper circuits help a little; more qubits shrink the gradients fast",
              "Left: accuracy against depth. Right: gradient size against qubit count"),
    "fourier": ("A classical model with the same sine-wave terms copies the VQC, and matches or exceeds it on D1",
                "Angle and re-uploading encodings at input scale 1; on D2 with angle encoding both are near chance. Not ZZ"),
    "noise": ("At this circuit depth, shots and noise cost less than one point of accuracy",
              "Each model trained once on the ideal simulator, then scored three ways"),
    "d3": ("On quantum states, classical measurements needed no more copies than the QCNN",
           "Ising phase classification, 8 spins: accuracy against copies of each test state"),
    "qboost": ("QAOA finds the best team far more often than chance, but brute force is exact",
               "Bonus: quantum as an optimizer for choosing 10 voting stumps"),
}


def main() -> None:
    print("Drawing figures from results/*.csv")
    fig_headline(*TITLES["headline"])
    fig_learning_curves(*TITLES["learning"])
    fig_encodings(*TITLES["encodings"])
    fig_depth_gradients(*TITLES["depth"])
    fig_fourier(*TITLES["fourier"])
    fig_noise(*TITLES["noise"])
    fig_d3(*TITLES["d3"])
    fig_circuit()
    fig_qboost(*TITLES["qboost"])


if __name__ == "__main__":
    main()
