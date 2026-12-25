"""Build application figures, paired comparisons, an application appendix PDF and slides.

Reads completed experiments only. Never trains, tunes, or chooses a threshold.
    python make_application_report.py
Optional team metadata: submission_metadata.json (see example file).

Outputs: report/application_appendix.pdf, slides/application_slides.pdf,
slides/application_speaker_notes.md and report/application_results.md. These cover
the application extension only. The competition submission (report/submission.pdf,
slides/presentation.pdf) is built by build_submission.py and covers the whole study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from application_analysis import capture_curve, paired_case_bootstrap
from decisions import decision_metrics

ROOT = Path(__file__).resolve().parent
INK, MUTED, TEAL, BLUE, ORANGE = "#122938", "#576b78", "#087f8c", "#4169c1", "#c46b38"
LABELS = {"logreg_pca": "Logistic / PCA", "svm_pca": "RBF SVM / PCA",
          "boost_pca": "Boosting / PCA", "mlp_matched": "Matched MLP",
          "vqc_angle": "Quantum VQC", "qkernel_angle": "Quantum kernel",
          "fourier_kernel_l1": "Classical equivalent", "fourier_kernel_l3": "Fourier kernel L=3",
          "logreg_full": "Logistic / all features", "boost_full": "Boosting / all features"}
TITLES = {"clinical": "Pathology review", "secom": "Manufacturing inspection", "scania": "Truck fault diagnosis"}
PRIMARY = {"clinical": ("recall95", "recall"), "secom": ("capacity10", "recall"),
           "scania": ("workshop_cost", "cost_per_case")}
DISPLAY = ["logreg_pca", "svm_pca", "vqc_angle", "qkernel_angle", "fourier_kernel_l1",
           "fourier_kernel_l3", "logreg_full", "boost_full"]
CURVE_MODELS = ["vqc_angle", "qkernel_angle", "fourier_kernel_l3", "svm_pca", "logreg_full", "boost_full"]
COLORS = {name: (BLUE if name == "vqc_angle" else TEAL if name == "qkernel_angle" else
                 "#238569" if name.startswith("fourier") else ORANGE if name.endswith("full") else MUTED)
          for name in LABELS}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white", "axes.axisbelow": True,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def save_figure(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def code_matches(recorded):
    """The results' code is the current code, or an audit proved them equivalent.

    The audit (experiments/audit_application_code.py) counts only while the
    current code and the audit script are exactly the audited versions.
    """
    from experiments.applications import code_hash
    from experiments.audit_application_code import OUTPUT, audit_hash
    current = code_hash()
    if recorded == current:
        return True
    if not OUTPUT.exists():
        return False
    proof = json.loads(OUTPUT.read_text())
    checks = proof.get("checks", [])
    return (proof["identical_outputs"] is True and proof["recorded_code_sha256"] == recorded
            and proof["current_code_sha256"] == current and proof["audit_sha256"] == audit_hash()
            # 40 = the default audit (5 draws x 2 seeds x 2 models x 2 input sets); fewer is too thin.
            and len(checks) == proof.get("n_checks") >= 40 and all(c["identical"] for c in checks))


def load_results(base):
    datasets = {}
    for name in TITLES:
        directory = base / name
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["quick"]:
            raise ValueError("Submission figures require full runs, not quick smoke tests")
        if manifest["trials"] != 10 or len(manifest["seeds"]) != 3:
            raise ValueError("Submission protocol requires 10 trials and three seeds per application")
        if not code_matches(manifest["code_sha256"]):
            raise ValueError(f"Application code changed after {name} results were produced; rerun the experiment, "
                             "or prove equivalence with python -m experiments.audit_application_code")
        metrics = pd.read_csv(directory / "metrics.csv")
        expected = set(LABELS)
        if set(metrics.model) != expected:
            raise ValueError(f"Incomplete {name} experiment: expected {sorted(expected)}")
        expected_rows = len(manifest["seeds"]) * (5 if name == "clinical" else 1)
        clean = metrics[(metrics.test_set == "cv_fold") & (metrics.policy == "default")]
        if not clean.groupby("model").size().eq(expected_rows).all():
            raise ValueError(f"Incomplete seed/fold coverage: {name}")
        predictions = pd.concat([pd.read_csv(directory / "models" / f"{model}_predictions.csv.gz")
                                 for model in LABELS], ignore_index=True)
        # Preserve the historical run; use the separately audited correction for
        # ideal angle comparisons, never a mixture of old and corrected kernels.
        from experiments.correct_angle_kernels import correction_hash
        correction = ROOT / "results/kernel_correction" / name
        if not (correction / "equivalence.json").exists():
            raise ValueError("Angle-kernel numerical correction is required. Run: "
                             "python -m experiments.correct_angle_kernels --dataset all")
        proof = json.loads((correction / "equivalence.json").read_text())
        provenance = json.loads((correction / "manifest.json").read_text())
        if (not proof["identical_scores_and_decisions"] or
                proof["correction_sha256"] != correction_hash() or
                provenance["original_manifest"] != manifest):
            raise ValueError(f"Stale or incompatible angle-kernel correction: {correction}")
        corrected = pd.read_csv(correction / "metrics.csv")
        angle_models = {"qkernel_angle", "fourier_kernel_l1"}
        if set(corrected.model) != angle_models:
            raise ValueError("Correction must contain both equivalent angle models")
        check = corrected[(corrected.test_set == "cv_fold") & (corrected.policy == "default")]
        if not check.groupby("model").size().eq(expected_rows).all():
            raise ValueError("Incomplete angle correction seed/fold coverage")
        metrics = pd.concat([metrics[~metrics.model.isin(angle_models)], corrected], ignore_index=True)
        predictions = pd.concat([predictions[~predictions.model.isin(angle_models)],
            *[pd.read_csv(correction / f"{model}_predictions.csv.gz") for model in sorted(angle_models)]],
            ignore_index=True)
        datasets[name] = (manifest, metrics, predictions)
    return datasets


def primary_table(name, metrics):
    policy, _ = PRIMARY[name]
    clean = metrics[(metrics.test_set == "cv_fold") & (metrics.policy == policy)]
    table = clean.groupby("model").mean(numeric_only=True)
    # Pool operational counts within a seed before averaging seeds. A fold with
    # one positive case must not get the same recall weight as a fold with nine.
    pooled = clean.groupby(["model", "seed"])[["tp", "fp", "fn", "tn", "cost", "n_test"]].sum()
    pooled["recall"] = pooled.tp / (pooled.tp + pooled.fn)
    pooled["specificity"] = pooled.tn / (pooled.tn + pooled.fp)
    pooled["precision"] = (pooled.tp / (pooled.tp + pooled.fp)).fillna(0)
    pooled["inspection_rate"] = (pooled.tp + pooled.fp) / pooled.n_test
    pooled["cost_per_case"] = pooled.cost / pooled.n_test
    pooled["accuracy"] = (pooled.tp + pooled.tn) / pooled.n_test
    pooled["f1"] = (2 * pooled.tp / (2 * pooled.tp + pooled.fp + pooled.fn)).fillna(0)
    pooled["balanced_accuracy"] = (pooled.recall + pooled.specificity) / 2
    columns = ["recall", "specificity", "precision", "inspection_rate", "cost_per_case",
               "accuracy", "f1", "balanced_accuracy"]
    table[columns] = pooled[columns].groupby("model").mean()
    return table


def build_analysis(datasets, base):
    rows = []
    for name, (_, metrics, predictions) in datasets.items():
        policy, metric = PRIMARY[name]
        reference = predictions[predictions.model == "vqc_angle"]
        population = predictions[(predictions.model == "logreg_pca") &
                                 (predictions.seed == predictions.seed.min())]
        if population.sample_index.duplicated().any():
            raise ValueError("baseline population contains repeated test cases within a seed")
        labels = population.label.to_numpy()
        baseline_rows = [{"policy": label, **decision_metrics(labels, np.zeros(len(labels)),
                           np.full(len(labels), prediction), fp_cost=10 if name == "scania" else 1,
                           fn_cost=500 if name == "scania" else 1)}
                         for label, prediction in (("review_nobody", -1), ("review_everybody", 1))]
        pd.DataFrame(baseline_rows).to_csv(base / name / "baselines.csv", index=False)
        for model in LABELS:
            if model == "vqc_angle":
                continue
            estimate = paired_case_bootstrap(predictions[predictions.model == model], reference,
                policy=policy, metric=metric, fp_cost=10 if name == "scania" else 1,
                fn_cost=500 if name == "scania" else 1,
                block_size=20 if name == "secom" else None)
            rows.append({"dataset": name, "model": model, "reference": "vqc_angle",
                         "policy": policy, "metric": metric, **estimate})
        curve = capture_curve(predictions, np.linspace(0, 1, 51))
        curve.to_csv(base / name / "capture_curves.csv", index=False)
    paired = pd.DataFrame(rows)
    paired.to_csv(base / "paired_comparisons.csv", index=False)
    return paired


def decision_figure(datasets):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (name, (_, metrics, _)) in zip(axes, datasets.items()):
        table = primary_table(name, metrics).reindex(DISPLAY)
        metric = PRIMARY[name][1]
        values = table[metric] * (1000 if name == "scania" else 100)
        positions = np.arange(len(table))
        ax.barh(positions, values, color=[COLORS[m] for m in table.index], height=.65)
        ax.set_yticks(positions, [LABELS[m] for m in table.index], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(TITLES[name], loc="left", fontsize=12, fontweight="bold", pad=15)
        ax.grid(axis="x", alpha=.15)
        ax.set_xlabel("Cost per 1,000 cases (lower is better)" if name == "scania" else "Failures / malignancies detected (%)", fontsize=8)
        ax.set_xlim(0, max(values.max() * 1.2, 100 if name != "scania" else 1))
        for position, value in zip(positions, values):
            ax.text(value + ax.get_xlim()[1] * .02, position, f"{value:.1f}", va="center", fontsize=8)
    fig.suptitle("Decisions on held-out data", x=.015, ha="left", fontsize=17, fontweight="bold")
    fig.text(.015, .015, "Pathology: calibration recall target 95%. Manufacturing: inspect at most 10%. Truck costs: 10 FP + 500 FN, benchmark units.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .05, 1, .93), w_pad=2)
    save_figure(fig, "applications_decisions")


def headline_figure(datasets):
    """Show matched controls alongside the unrestricted deployment reference."""
    models = ["vqc_angle", "qkernel_angle", "fourier_kernel_l1", "mlp_matched", "boost_full"]
    tables = {name: primary_table(name, metrics) for name, (_, metrics, _) in datasets.items()}
    rows = [[LABELS[model], f"{tables['clinical'].loc[model, 'recall']:.1%}",
             f"{tables['secom'].loc[model, 'recall']:.1%}",
             f"{tables['scania'].loc[model, 'cost_per_case'] * 1000:,.0f}"] for model in models]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.axis("off")
    headers = ["Model", "Pathology\nRecall", "Manufacturing\nFailure recall", "Truck diagnosis\nCost / 1,000"]
    table = ax.table(cellText=rows, colLabels=headers, colWidths=[.31, .22, .23, .24],
                     cellLoc="center", bbox=[0, .12, 1, .80])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e2e9ec")
        cell.set_linewidth(.7)
        if r == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", weight="bold", fontsize=9)
        else:
            cell.set_facecolor("#f1f7f7" if r % 2 else "white")
            if c == 0:
                cell.set_text_props(ha="left", color=COLORS[models[r - 1]])
    fig.text(.015, .97, "Operational outcomes on held-out cases", fontsize=13, weight="bold", va="top")
    fig.text(.015, .035, "Pathology: 95% calibration recall target. Manufacturing: 10% inspection capacity. Truck cost: 10 FP + 500 FN (lower is better).", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=.02, right=.98, top=.9, bottom=.07)
    save_figure(fig, "applications_headline")


def curve_figure(base):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, name in zip(axes, TITLES):
        curve = pd.read_csv(base / name / "capture_curves.csv")
        for model in CURVE_MODELS:
            group = curve[curve.model == model].groupby("capacity").recall.mean()
            ax.plot(group.index * 100, group * 100, label=LABELS[model], color=COLORS[model],
                    linestyle="-" if model in ("vqc_angle", "qkernel_angle") else "--", linewidth=1.6)
        ax.plot([0, 100], [0, 100], color="#b4bcc3", linestyle=":", linewidth=1)
        ax.set(title=TITLES[name], xlabel="Inspection capacity (%)", xlim=(0, 100), ylim=(0, 102))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Positive cases detected (%)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .17, 1, 1))
    save_figure(fig, "applications_capacity")


def robustness_figure(datasets):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, (_, metrics, _)) in zip(axes, datasets.items()):
        table = metrics[metrics.policy == "default"].groupby(["model", "test_set"]).average_precision.mean().unstack()
        models = DISPLAY
        image = table.reindex(models)[["cv_fold", "sensor_noise_5pct", "missing_5pct"]].to_numpy()
        ax.imshow(image, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_yticks(range(len(models)), [LABELS[m] for m in models], fontsize=8)
        ax.set_xticks(range(3), ["Clean", "Noise 5%", "Missing 5%"], fontsize=8)
        ax.set_title(TITLES[name], loc="left", fontweight="bold")
        for r in range(len(models)):
            for c in range(3):
                ax.text(c, r, f"{image[r,c]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if image[r,c] > .65 else INK)
    fig.suptitle("Average precision under illustrative measurement stress", x=.015, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .92))
    save_figure(fig, "applications_robustness")


def quantum_figure():
    path = ROOT / "results/quantum_verification/metrics.csv"
    if not path.exists():
        raise FileNotFoundError("Run python -m experiments.quantum_verification first")
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, condition, title in zip(axes, ["cv_fold", "control_drift_0.20rad", "critical"],
                                     ["Prepared states", "Control drift: 0.20 rad", "Near the crossover"]):
        for model, color, label in [("qcnn", BLUE, "QCNN"), ("measurements_physics", ORANGE, "Local measurements"),
                                    ("measurements_histogram", MUTED, "Outcome histograms")]:
            part = df[(df.model == model) & (df.test_set == condition) & np.isfinite(df.n_copies)]
            means = part.groupby("n_copies").accuracy.mean()
            ax.plot(means.index, means * 100, marker="o", color=color, label=label)
        ax.set(title=title, xlabel="Copies per test state", xscale="log", ylim=(40, 102))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Acceptance accuracy (%)")
    axes[-1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_figure(fig, "quantum_verification")


def resource_figure(datasets):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(datasets))
    for offset, model in [(-.18, "vqc_angle"), (.18, "qkernel_angle")]:
        values = []
        for _, metrics, _ in datasets.values():
            rows = metrics[(metrics.model == model) & (metrics.policy == "default") &
                           (metrics.test_set == "cv_fold")]
            values.append((rows.hardware_infer_shots_est / rows.n_test).mean())
        axes[0].bar(x + offset, values, width=.35, color=COLORS[model], label=LABELS[model])
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, [TITLES[n] for n in datasets], fontsize=8)
    axes[0].set_ylabel("Estimated measurement shots per test case")
    axes[0].set_title("Hardware workload, separate from simulator time", fontsize=11)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis="y", alpha=.15)
    audit = pd.read_csv(ROOT / "results/kernel_audit/equivalence.csv")
    for freq, group in audit.groupby("max_freq"):
        axes[1].plot(group.qubits, group.explicit_matrix_bytes, marker="o", label=f"Explicit L={freq}")
    first = audit[audit.max_freq == 1]
    axes[1].plot(first.qubits, first.implicit_matrix_bytes, color=TEAL, linewidth=3, label="Implicit kernel output")
    axes[1].set(yscale="log", xlabel="Input dimensions / qubits", ylabel="Output array bytes (32 samples)")
    axes[1].set_title("A large basis does not require explicit expansion", fontsize=11)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=.15)
    fig.text(.01, .015, "Final-fit/inference estimates exclude tuning and calibration. Classical equivalents require zero quantum shots, but still use CPU and memory.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save_figure(fig, "applications_resources")


def page_header(fig, number, title, subtitle=""):
    fig.text(.07, .965, "Q HORIZON 2026   /   THE DATA SPECTRUM", fontsize=8, color=TEAL, weight="bold")
    fig.text(.07, .915, title, fontsize=23, weight="bold", va="top")
    if subtitle:
        fig.text(.07, .865, subtitle, fontsize=10, color=MUTED, va="top")
    fig.text(.93, .025, str(number), ha="right", fontsize=9, color=MUTED)


def paragraph(fig, x, y, text, width=100, size=10, lineheight=.017, color=INK):
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    fig.text(x, y, "\n".join(lines), fontsize=size, va="top", color=color, linespacing=1.4)
    return y - lineheight * len(lines) - .015


def image_on_page(fig, name, rect):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(ROOT / "figures" / f"{name}.png"))
    ax.axis("off")


def key_findings(datasets):
    findings = []
    for name, (_, metrics, _) in datasets.items():
        table = primary_table(name, metrics)
        if name == "scania":
            findings.append(f"Truck diagnosis: VQC cost {table.loc['vqc_angle','cost_per_case'] * 1000:.0f} units per 1,000 cases; "
                            f"all-feature boosting {table.loc['boost_full','cost_per_case'] * 1000:.0f}. Costs are benchmark units.")
        elif name == "secom":
            findings.append(f"Manufacturing: at 10% inspection capacity, VQC detects {table.loc['vqc_angle','recall']:.1%} of failures; "
                            f"all-feature boosting detects {table.loc['boost_full','recall']:.1%} on the chronological holdout.")
        else:
            findings.append(f"Pathology: with a 95% calibration recall target, held-out VQC recall is {table.loc['vqc_angle','recall']:.1%} "
                            f"and all-feature boosting recall is {table.loc['boost_full','recall']:.1%}. The target is not a test guarantee.")
    return findings


def build_pdf(datasets, metadata, paired):
    findings = key_findings(datasets)
    pdf_path = ROOT / "report/application_appendix.pdf"
    preview = ROOT / "results/tmp/submission_preview"
    preview.mkdir(parents=True, exist_ok=True)
    with PdfPages(pdf_path, metadata={"Title": "When does a quantum classifier earn its keep?",
                                     "Author": metadata.get("team_name", "Q Horizon team")}) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        page_header(fig, 1, "When does quantum earn its keep?", "A reproducible comparison of useful decisions, model geometry, and resource cost")
        y = paragraph(fig, .07, .81, "Question. Can a small quantum classifier improve an operational decision under realistic data and resource constraints? We compare the same four-component inputs, then add classical deployment references using all available features. Every quantum circuit uses at most 10 qubits and runs in simulation.")
        y = paragraph(fig, .07, y, "Applications. Pathology review uses 569 breast-mass samples; manufacturing inspection uses 1,567 SECOM production records, including 104 failed line tests; truck diagnosis preserves Scania's official 60,000/16,000 train/test split. Positive labels mean malignant, failed line test, and APS-related fault respectively.")
        image_on_page(fig, "applications_headline", [.04, .34, .92, .30])
        y = .29
        for finding in findings:
            y = paragraph(fig, .07, y, finding, size=9, width=110, lineheight=.015)
        truck = datasets['scania'][2]
        cohort = truck[(truck.model == "logreg_pca") & (truck.seed == truck.seed.min())]
        nobody = 500 * (cohort.label == 1).mean() * 1000
        everybody = 10 * (cohort.label == -1).mean() * 1000
        paragraph(fig, .07, .12, f"No-learning truck references: review nobody costs {nobody:,.0f} units per 1,000 cases; review everybody costs {everybody:,.0f}. These policies are fixed controls, not chosen using test results.", size=8.5, width=115, color=MUTED)
        paragraph(fig, .07, .065, "Interpretation. These retrospective benchmarks and simulated laboratory experiments do not establish computational quantum advantage or operational deployment.", size=9, color=MUTED, width=110)
        pdf.savefig(fig); fig.savefig(preview / "page1.png", dpi=140); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        page_header(fig, 2, "A classifier must support a decision", "Capacity constraints and costly mistakes change what it means to perform well")
        paragraph(fig, .07, .81, "Where a policy needs a threshold, it is set only on separate calibration data. The pathology policy chooses the highest calibration threshold reaching 95% empirical recall. Manufacturing ranks each incoming test batch and inspects at most 10%, with a stable label-independent tie rule. Scania minimizes 10 x false positives + 500 x false negatives on calibration data. Frozen thresholds are then applied to test cases.")
        image_on_page(fig, "applications_capacity", [.045, .48, .91, .24])
        image_on_page(fig, "applications_robustness", [.045, .20, .91, .25])
        paragraph(fig, .07, .18, "Measurement stress. Additive noise has standard deviation 5% of each training feature's standard deviation; missingness independently hides 5% of test entries. Imputation and preprocessing remain frozen. These are illustrative distribution shifts, not measurements of a specific deployment.", width=108, size=9)
        paragraph(fig, .07, .09, "Uncertainty. Paired comparisons average repeated seeds within each case before resampling. SECOM uses circular blocks of 20 chronological cases to allow local dependence; other applications use stratified case resampling. Intervals condition on fitted models and the observed test population, excluding full retraining and population-shift uncertainty. See results/applications/paired_comparisons.csv.", width=108, size=9, color=MUTED)
        pdf.savefig(fig); fig.savefig(preview / "page2.png", dpi=140); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        page_header(fig, 3, "Geometry and quantum advantage", "A large feature space can still have a cheap classical kernel")
        y = paragraph(fig, .07, .81, "Explanation. At four qubits the angle VQC lies in an 81-term Fourier span. A classical fit reproduced its outputs with R-squared 1.000 on held-out data. The classical model chooses coefficients freely; the circuit reaches a constrained subset of that span.")
        fig.text(.09, y - .04, r"$K_L(x,z)=\prod_i\left[1+\sum_{k=1}^{L}\cos(k(x_i-z_i))\right]/(L+1)^d$", fontsize=14, color=TEAL)
        y -= .09
        y = paragraph(fig, .07, y, "This exact normalized Fourier kernel costs O(dL) per pair without expanding (2L+1)^d columns. At L=1 it equals angle-encoded quantum fidelity. Both ideal implementations use the same analytic arithmetic, independently verified against circuits, to prevent roundoff-driven ranking differences. Large basis size alone establishes no computational advantage.")
        audit = pd.read_csv(ROOT / "results/kernel_audit/d2_metrics.csv")
        table = audit.groupby(["n_features", "model"]).accuracy.mean().unstack()
        text = "D2 audit, regenerated and deduplicated: " + "; ".join(
            f"{int(n)} features: ZZ {row['qkernel_zz']:.1%}, classical density {row['density_classical']:.1%}, RBF {row['svm_rbf']:.1%}"
            for n, row in table.iterrows()) + ". The reference classically simulates states with only 4 or 8 amplitudes. This demonstrates matched geometry."
        paragraph(fig, .07, y, text, width=105, size=9)
        image_on_page(fig, "quantum_verification", [.045, .25, .91, .25])
        paragraph(fig, .07, .22, "Laboratory application. An eight-spin Ising simulator supplies states; the task accepts the ordered-phase class and rejects the other. QCNN processing is compared with Z/X measurement features at equal test-copy budgets, including coherent local rotation drift and a held-out near-crossover set. Training uses exact expectations for QCNN and resampled measurements classically: total-copy efficiency is not established.", size=9, width=108)
        paragraph(fig, .07, .09, "Hardware work is estimated separately from simulator time. For a quantum kernel, m training samples require m(m-1)/2 nontrivial training overlaps and m overlaps per test case. VQC training estimates use parameter-shift circuit counts. Shot budgets exclude tuning and calibration and do not include queue or reset latency.", size=9, width=108, color=MUTED)
        pdf.savefig(fig); fig.savefig(preview / "page3.png", dpi=140); plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        page_header(fig, 4, "Methods, limits, and reproduction", "All reported application numbers are read from saved evaluation outputs")
        y = .81
        blocks = [
            "Protocol. Every application model receives 10 random hyperparameter trials selected by average precision. Calibration is reserved before tuning and excluded from all model fitting; after calibration no refit occurs. Imputation, constant-feature removal, scaling, PCA and angle rescaling fit training rows only. Clinical evaluation uses five stratified folds and three seeds. SECOM trains on the earliest 75% and tests on later timestamps. Scania preserves its official holdout.",
            "Baselines. Logistic regression, RBF SVM, boosting, a parameter-matched MLP, VQC, quantum kernel, and Fourier kernels share four PCA inputs and matched sample cohorts. All-feature logistic and boosting models are separate deployment references. Scania caps matched outer training at 2,400 rows; deployment references use the complete 60,000-row training population. Each method then reserves 20% for calibration.",
            "Limits. The public datasets are historical; external population validation is absent. Temporal and official holdouts are reused across seeds, so seed repetitions are not independent datasets. SECOM sensors are anonymized and no causal or advance-warning claim is made. Scania predicts fault source rather than future time-to-failure. Quantum data are simulated, with finite-chain phase labels. Simulator wall times depend on machine load; hardware counts are estimates. Classical simulation references are feasible at these small circuit sizes.",
            "Reproduction. Python 3.12 and pinned requirements.txt. Run python -m pytest -q; python -m experiments.applications --dataset all; python -m experiments.kernel_audit; python -m experiments.quantum_verification; python -m experiments.correct_angle_kernels --dataset all; python make_application_report.py. Archives are SHA-256 checked. Manifests record sources, configuration, versions, seeds and code hashes. Checkpoints allow --resume only for unchanged configurations.",
            "AI assistance. Claude Code supported the original experimental study. Codex implemented the application extensions, leakage tests, classical-equivalence audit, analysis and generated report/slides. Human review, contribution attribution and presentation rehearsal remain the team's responsibility.",
        ]
        for block in blocks:
            y = paragraph(fig, .07, y, block, width=110, size=9, lineheight=.015)
        team = metadata.get("team_name")
        if team:
            members = "; ".join(f"{m['name']}: {m['contribution']}" for m in metadata.get("members", []))
            y = paragraph(fig, .07, y, f"Team. {team}. {members} Repository: {metadata.get('repository_url', '')}", width=110, size=9)
        else:
            y = paragraph(fig, .07, y, "Team attribution is pending. Complete submission_metadata.json before submitting.", width=110, size=9, color=MUTED)
        refs = ["Sources: UCI datasets 17 (WDBC), 179 (SECOM), 421 (Scania APS).",
                "Schuld, Sweke & Meyer, Phys. Rev. A 103, 032430 (2021), doi:10.1103/PhysRevA.103.032430.",
                "Schuld, Supervised quantum machine learning models are kernel methods, arXiv:2101.11020.",
                "Huang et al., Nat. Commun. 12, 2631 (2021), doi:10.1038/s41467-021-22539-9.",
                "Cong, Choi & Lukin, Quantum convolutional neural networks, arXiv:1810.03787.",
                "Herrmann et al., experimental phase recognition, arXiv:2109.05909. Full source links: docs/applications.md."]
        paragraph(fig, .07, min(y, .16), " ".join(refs), width=112, size=7.5, lineheight=.012, color=MUTED)
        pdf.savefig(fig); fig.savefig(preview / "page4.png", dpi=140); plt.close(fig)
    print(f"Wrote {pdf_path} (4 pages)")


def build_slides(datasets, metadata):
    slides = [
        ("When does a quantum classifier earn its keep?", "30 seconds", None,
         ["Three practical decisions: pathology review, manufacturing inspection, truck diagnosis.",
          "We compare decision quality, classical equivalents, and estimated hardware work."]),
        ("The operational question", "40 seconds", None,
         ["Pathology: a 95% recall target chosen on calibration data.", "Manufacturing: inspect at most 10% of each batch.",
          "Truck diagnosis: minimize 10 x unnecessary checks + 500 x missed APS faults."]),
        ("A comparison we can defend", "40 seconds", None,
         ["Training, calibration and test remain separate. Every model gets 10 tuning trials.",
          "Shared PCA inputs for controlled comparisons; all-feature classical deployment references.",
          "Chronological manufacturing holdout; official truck holdout; paired case uncertainty."]),
        ("Decisions on held-out cases", "60 seconds", "applications_headline", []),
        ("Why the encoding matters", "60 seconds", None,
         ["The simple VQC lies in a Fourier span; a classical model can reproduce its output.",
          "An implicit kernel accesses the full Fourier basis without exponential feature expansion.",
          "At L=1 the classical kernel equals the angle quantum kernel exactly.",
          "On D2, small explicit density features expose the same geometry classically."]),
        ("Where quantum data enters the workflow", "40 seconds", "quantum_verification",
         ["A simulated phase-verification application, with equal test copies and control drift."]),
        ("What we learned", "30 seconds", None,
         [*key_findings(datasets), "No computational quantum advantage is demonstrated at these sizes.",
          "The contribution is a reproducible way to decide when a quantum model is useful."]),
    ]
    with PdfPages(ROOT / "slides/application_slides.pdf") as pdf:
        for i, (title, duration, image, bullets) in enumerate(slides, 1):
            fig = plt.figure(figsize=(16, 9))
            fig.text(.055, .92, "Q HORIZON 2026   /   THE DATA SPECTRUM", fontsize=13, color=TEAL, weight="bold")
            fig.text(.055, .82, title, fontsize=29, weight="bold", va="top")
            if image:
                image_on_page(fig, image, [.035, .14, .93, .57])
                if bullets:
                    paragraph(fig, .06, .12, bullets[0], width=140, size=14, lineheight=.025)
            else:
                y = .64
                for bullet in bullets:
                    y = paragraph(fig, .07, y, bullet, width=115 if i == 7 else 105,
                                  size=18 if i == 7 else 20, lineheight=.036 if i == 7 else .045) - .025
            fig.text(.055, .045, metadata.get("team_name") or "Team attribution pending", fontsize=11, color=MUTED)
            fig.text(.945, .045, f"{i} / 7    |    {duration}", fontsize=11, ha="right", color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)
    print("Wrote slides/application_slides.pdf (7 slides, application extension only)")
    notes = ["# Application extension slides: speaker notes", "", "Generated from the same completed experiments as application_slides.pdf. These cover the application extension only; the competition talk is slides/presentation.pdf with slides/speaker_notes.md.", ""]
    for i, (title, duration, image, bullets) in enumerate(slides, 1):
        notes.extend([f"## {i}. {title} ({duration})", ""])
        if i == 4:
            notes.extend(key_findings(datasets))
        else:
            notes.extend(bullets)
        if i == 5:
            notes.append("D2's exact classical density-feature reference also reaches 100% after deduplication and independent regeneration. The claim is matched feature geometry, not computational quantum advantage.")
        if i == 6:
            notes.append("The copy budget is equal at testing only. Training uses exact QCNN expectations and resampled classical measurements. The states are simulated, and an eight-spin system has a crossover rather than a sharp thermodynamic transition.")
        notes.append("")
    (ROOT / "slides/application_speaker_notes.md").write_text("\n".join(notes), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/applications")
    args = parser.parse_args()
    (ROOT / "figures").mkdir(exist_ok=True)
    metadata_path = ROOT / "submission_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    datasets = load_results(args.results)
    paired = build_analysis(datasets, args.results)
    decision_figure(datasets)
    headline_figure(datasets)
    curve_figure(args.results)
    robustness_figure(datasets)
    quantum_figure()
    resource_figure(datasets)
    build_pdf(datasets, metadata, paired)
    build_slides(datasets, metadata)
    lines = ["# Application results", "", "Generated from full saved experiments; no training occurs during report generation.", "",
             "Operational counts are pooled across folds within each seed, then averaged across seeds. Average precision is averaged across folds, since raw scores from different fitted models are not cross-calibrated. Scania costs are benchmark units; unit costs elsewhere count errors and have no financial interpretation.", ""]
    for name, (_, metrics, _) in datasets.items():
        lines.extend([f"## {TITLES[name]}", "", key_findings(datasets)[list(TITLES).index(name)], "", "```text",
                      primary_table(name, metrics)[["average_precision", "recall", "precision", "inspection_rate", "cost_per_case"]].round(4).to_string(), "```", ""])
    lines.extend(["## Paired uncertainty", "", "Intervals condition on fitted models and the observed test population. Repeated seeds are averaged within each case. SECOM uses circular blocks of 20 chronological cases; others use stratified case resampling.", "", "```text", paired.round(4).to_string(index=False), "```", ""])
    (ROOT / "report/application_results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
