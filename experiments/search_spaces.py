"""Hyperparameter search spaces. Every model gets the same number of random
draws (``evaluate.DEFAULT_N_TRIALS``) from its own space, so tuning effort is equal.

Kept in one file so the spaces are easy to review for fairness.
"""

from scipy.stats import loguniform

# VQC loss and decision threshold (see docs/design_choices.md, "Readout and loss").
VQC_OUTPUT = {"loss": ["mse", "logistic"], "class_weight": [None, "balanced"],
              "threshold": ["zero", "train"]}

SPACES = {
    "logistic_regression": {"C": loguniform(1e-3, 1e3)},
    "svm_rbf": {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-3, 1e1)},
    "mlp": {"alpha": loguniform(1e-5, 1e-1), "learning_rate_init": loguniform(1e-3, 1e-1)},
    "vqc": {"lr": loguniform(5e-3, 2e-1), "n_layers": [1, 2, 3], "epochs": [20, 30, 40],
            **VQC_OUTPUT},
    "qkernel": {"C": loguniform(1e-2, 1e3)},
}

QUICK_SPACES = {**SPACES, "vqc": {"lr": loguniform(5e-3, 2e-1), "n_layers": [1, 2], "epochs": [3],
                                  **VQC_OUTPUT}}

# Fourier-feature models (prompt 04). "fourier_reupload" may use up to 3
# frequencies, matching the VQC's maximum of 3 re-uploading layers.
SPACES["fourier_angle"] = {"C": loguniform(1e-3, 1e3)}
SPACES["fourier_reupload"] = {"C": loguniform(1e-3, 1e3), "max_freq": [1, 2, 3]}
QUICK_SPACES["fourier_angle"] = SPACES["fourier_angle"]
QUICK_SPACES["fourier_reupload"] = {"C": loguniform(1e-3, 1e3), "max_freq": [1, 2]}
