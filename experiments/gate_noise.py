"""A4: gate-level noise on the evaluated models, and compiled circuit sizes.

Pre-registered in ``docs/preregistration_extra.md``. Same models and protocol as
``gold_noise`` (default hyperparameters, trained exact once per fold), but the
noise is applied after EVERY gate instead of after whole blocks:

- after each two-qubit gate: depolarizing with p2 on each of its qubits
  (an approximation of two-qubit depolarizing);
- after each one-qubit gate: depolarizing with p1 = p2 / 10;
- readout bit flips with probability 1%; then 1,024 shots.

The noisy evaluation is selected through ``eval_mode = "gate:<p2>"`` on two thin
subclasses, so ``evaluate.py`` and the frozen model code stay unchanged.

    python -m experiments.gate_noise [--quick]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from data import load_d1, load_d2
from evaluate import evaluate
from models_quantum import (ENCODINGS, SHOTS, QuantumKernelSVC, VQCClassifier, angle_encoding,
                            ansatz_layer)

ROOT = Path(__file__).resolve().parent.parent
P2_VALUES = (0.0, 0.001, 0.003, 0.01, 0.03)
READOUT = 0.01


def _p2(eval_mode: str) -> float:
    return float(eval_mode.split(":", 1)[1])


def noise_model(p2: float) -> qml.NoiseModel:
    def is_gate(n):
        return qml.BooleanFn(lambda op: len(op.wires) == n
                             and not isinstance(op, qml.operation.Channel))

    def one(op, **kw):
        for w in op.wires:
            qml.DepolarizingChannel(p2 / 10.0, wires=w)

    def two(op, **kw):
        for w in op.wires:
            qml.DepolarizingChannel(p2, wires=w)

    return qml.NoiseModel({is_gate(1): one, is_gate(2): two})


class GateNoiseVQC(VQCClassifier):
    """VQCClassifier with an extra evaluation mode ``gate:<p2>``."""

    def _build_qnode(self, eval_mode: str = "exact"):
        if not eval_mode.startswith("gate:"):
            return super()._build_qnode(eval_mode)
        reupload = self.encoding == "reupload"
        encode = angle_encoding if reupload else ENCODINGS[self.encoding]
        wires = list(range(self.n_qubits))
        dev = qml.device("default.mixed", wires=self.n_qubits, seed=self.seed)

        @qml.qnode(dev, shots=SHOTS)
        def circuit(x, weights):
            for layer in range(self.n_layers):
                if layer == 0 or reupload:
                    encode(self.scale * x, wires)
                ansatz_layer(weights[layer], wires, self.entanglement)
            qml.BitFlip(READOUT, wires=0)
            return qml.expval(qml.PauliZ(0))

        return qml.add_noise(circuit, noise_model(_p2(eval_mode)))


class GateNoiseKernelSVC(QuantumKernelSVC):
    """QuantumKernelSVC with an extra test-kernel mode ``gate:<p2>``."""

    def _gate_overlap(self, A, B, p2: float, chunk: int = 4096):
        encode = ENCODINGS[self.encoding]
        wires = list(range(self.n_qubits))
        dev = qml.device("default.mixed", wires=self.n_qubits)

        @qml.qnode(dev)
        def circuit(x1, x2):
            encode(self.scale * x1, wires)
            qml.adjoint(encode)(self.scale * x2, wires)
            for w in wires:
                qml.BitFlip(READOUT, wires=w)
            return qml.probs(wires=wires)

        noisy = qml.add_noise(circuit, noise_model(p2))
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        ia, ib = (g.ravel() for g in np.meshgrid(np.arange(len(A)), np.arange(len(B)),
                                                 indexing="ij"))
        p0 = np.concatenate([
            np.asarray(noisy(A[ia[i:i + chunk]], B[ib[i:i + chunk]])).reshape(
                -1, 2 ** self.n_qubits)[:, 0]
            for i in range(0, len(ia), chunk)])
        return p0.reshape(len(A), len(B))

    def _test_kernel(self, X):
        if not str(self.eval_mode).startswith("gate:"):
            return super()._test_kernel(X)
        p0 = self._gate_overlap(X, self.X_train_, _p2(self.eval_mode))
        rng = np.random.default_rng(self.seed)
        return rng.binomial(SHOTS, np.clip(p0, 0.0, 1.0)) / SHOTS


# --------------------------------------------------------------------------- #
# Circuit sizes before and after compiling for heavy-hex hardware             #
# --------------------------------------------------------------------------- #
def compiled_sizes() -> pd.DataFrame:
    from qiskit import qasm2, transpile
    from qiskit.transpiler import CouplingMap

    coupling = CouplingMap.from_heavy_hex(3)
    rng = np.random.default_rng(0)
    rows = []
    for name, nq, enc, kind in [("D1 angle kernel", 4, "angle", "kernel"),
                                ("D1 angle VQC (2 layers, ring)", 4, "angle", "vqc"),
                                ("D2 ZZ kernel", 2, "zz", "kernel"),
                                ("D2 ZZ VQC (2 layers, ring)", 2, "zz", "vqc")]:
        wires = list(range(nq))
        dev = qml.device("default.qubit", wires=nq)
        x1, x2 = rng.uniform(0, np.pi, nq), rng.uniform(0, np.pi, nq)
        w = rng.normal(0, 0.1, (2, nq, 2))

        if kind == "kernel":
            def body():
                ENCODINGS[enc](x1, wires)
                qml.adjoint(ENCODINGS[enc])(x2, wires)
                return qml.probs(wires=wires)
        else:
            def body():
                ENCODINGS[enc](x1, wires)
                for layer in range(2):
                    ansatz_layer(w[layer], wires, "ring")
                return qml.expval(qml.PauliZ(0))

        qnode = qml.QNode(body, dev)
        tape = qml.workflow.construct_tape(qnode)()
        logical = sum(1 for op in tape.expand(depth=5).operations if op.name == "CNOT")
        qc = qasm2.loads(qml.to_openqasm(qnode, measure_all=True)())
        tqc = transpile(qc, coupling_map=coupling, basis_gates=["cx", "rz", "sx", "x"],
                        optimization_level=1, seed_transpiler=0)
        ops = tqc.count_ops()
        rows.append({"circuit": name, "qubits": nq, "logical_cnots": logical,
                     "compiled_cx": int(ops.get("cx", 0)),
                     "compiled_depth": tqc.depth(), "compiled_ops": int(sum(ops.values()))})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    quick = p.parse_args().quick
    out = ROOT / "results" / ("tmp/gate_noise_quick" if quick else "gate_noise")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    sizes = compiled_sizes()
    sizes.to_csv(out / "compiled_sizes.csv", index=False)
    print(sizes.to_string(index=False), flush=True)

    epochs = 3 if quick else 30
    modes = ("exact",) + tuple(f"gate:{p}" for p in ((0.0, 0.01) if quick else P2_VALUES))
    X1, y1 = load_d1()
    X2, y2 = load_d2(n_features=2, seed=0)
    setups = [("D1", X1, y1, 4, np.pi, "angle"), ("D2", X2, y2, None, None, "zz")]
    frames = []
    for dataset, X, y, n_comp, amax, enc in setups:
        nq = n_comp or X.shape[1]
        models = {
            f"vqc_{enc}": lambda seed, nq=nq, enc=enc: GateNoiseVQC(
                n_qubits=nq, encoding=enc, epochs=epochs, seed=seed),
            f"qkernel_{enc}": lambda seed, nq=nq, enc=enc: GateNoiseKernelSVC(
                n_qubits=nq, encoding=enc, seed=seed),
        }
        for name, factory in models.items():
            t0 = time.perf_counter()
            frames.append(evaluate(factory, X, y, name=name, dataset=dataset,
                                   n_components=n_comp, angle_max=amax, seeds=(0,),
                                   n_splits=2 if quick else 5, eval_modes=modes,
                                   train_size=100 if quick else None))
            print(f"  {dataset} {name:<16} done in {time.perf_counter() - t0:7.1f} s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["p2"] = df.eval_mode.map(lambda m: _p2(m) if m.startswith("gate:") else np.nan)
    df.to_csv(out / "gate_noise.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "preregistration": "docs/preregistration_extra.md (A4)", "quick": quick,
        "p2_values": P2_VALUES, "p1": "p2 / 10", "readout": READOUT, "shots": SHOTS,
        "seeds": [0], "folds": 2 if quick else 5,
        "two_qubit_noise": "single-qubit depolarizing p2 on each qubit after every CNOT",
    }, indent=2) + "\n")
    summary = df.groupby(["dataset", "model", "eval_mode"]).accuracy.agg(["mean", "std"])
    print("\n" + summary.round(4).to_string())
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
