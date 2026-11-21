"""Transparent hardware-work estimates, distinct from measured simulator time.

No queue, compilation, reset or network latency is assumed. Training estimates
cover the final fit only, excluding tuning and calibration. Quantum kernels
reuse the symmetric training matrix and its known unit diagonal.
"""

from __future__ import annotations


def estimate_resources(model, n_train: int, n_test: int, shots: int = 1024) -> dict:
    from models_quantum import QuantumKernelSVC, VQCClassifier

    base = {"qubits": 0, "two_qubit_gates_per_circuit": 0,
            "hardware_train_circuits_est": 0, "hardware_infer_circuits_est": 0,
            "hardware_train_shots_est": 0, "hardware_infer_shots_est": 0,
            "resource_scope": "final_fit_and_this_test_batch; excludes_tuning_calibration"}
    if not isinstance(model, (QuantumKernelSVC, VQCClassifier)):
        return base
    n = model.n_qubits
    zz_cnot = 4 * (n * (n - 1) // 2) if model.encoding == "zz" else 0
    if isinstance(model, QuantumKernelSVC):
        train, infer = n_train * (n_train - 1) // 2, n_test * n_train
        gates = 2 * zz_cnot  # encode and uncompute
    else:
        # Parameter-shift: two shifted circuits per rotation plus a forward pass
        # per training sample and epoch. The bias is optimized classically.
        train = (2 * int(model.weights_.size) + 1) * n_train * model.epochs
        infer = n_test
        ent = 0 if model.entanglement == "none" else max(0, n - 1)
        if model.entanglement == "ring" and n > 2:
            ent += 1
        gates = zz_cnot + ent * model.n_layers
    return {**base, "qubits": n, "two_qubit_gates_per_circuit": gates,
            "hardware_train_circuits_est": train, "hardware_infer_circuits_est": infer,
            "hardware_train_shots_est": train * shots,
            "hardware_infer_shots_est": infer * shots}
