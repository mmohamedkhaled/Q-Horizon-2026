"""Gold (H4): do gradients vanish as circuits grow? (barren plateaus)

For each qubit count and depth, draw random inputs and random parameters, and
record the gradient of the circuit output with respect to EVERY parameter. We
report the variance across draws, averaged over parameters. If it shrinks
exponentially with qubit count, the circuit becomes untrainable at scale
(McClean et al., 2018).

We average over parameters rather than tracking one: with a CNOT ring at
depth 1, <Z_0> does not depend on qubit 0's own rotations at all (pushing Z_0
back through the ring turns it into Z_1 Z_2 ... Z_{n-1}), so any single
parameter can give a misleading zero.

Two readouts are compared:
  * local:  <Z_0>             (what our VQC uses)
  * global: <Z_0 Z_1 ... Z_n> (a product over every qubit)
Theory predicts global readouts flatten much faster (Cerezo et al., 2021).

Two ways of drawing the parameters are compared:
  * uniform: every angle uniform in [0, 2*pi] (the worst case studied in theory)
  * small:   every angle from N(0, 0.1), which is how our VQC actually starts

    python -m experiments.gold_gradients [--quick]
"""

from __future__ import annotations

import time
from functools import reduce

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from experiments.common import Settings
from models_quantum import MAX_QUBITS, angle_encoding, ansatz_layer


def grad_samples(n_qubits: int, n_layers: int, readout: str, n_samples: int, seed: int,
                 init: str = "uniform"):
    assert n_qubits <= MAX_QUBITS
    wires = list(range(n_qubits))
    dev = qml.device("default.qubit", wires=n_qubits)
    obs = qml.PauliZ(0) if readout == "local" else reduce(lambda a, b: a @ b,
                                                          [qml.PauliZ(w) for w in wires])

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(weights, x):
        angle_encoding(x, wires)
        for layer in range(n_layers):
            ansatz_layer(weights[layer], wires, "ring")
        return qml.expval(obs)

    grad_fn = qml.grad(circuit, argnums=0)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        shape = (n_layers, n_qubits, 2)
        raw = rng.uniform(0, 2 * np.pi, shape) if init == "uniform" else rng.normal(0, 0.1, shape)
        w = pnp.array(raw, requires_grad=True)
        x = pnp.array(rng.uniform(0, np.pi, n_qubits), requires_grad=False)
        out.append(np.asarray(grad_fn(w, x)).ravel())
    return np.array(out)  # (n_samples, n_params)


def main() -> None:
    s = Settings.from_args(__doc__)
    start = time.perf_counter()
    qubits = (2, 4) if s.quick else (2, 4, 6, 8, 10)
    depths = (1, 2) if s.quick else (1, 2, 3, 4)
    n_samples = 20 if s.quick else 200
    rows = []
    for init in ("uniform", "small"):
        for readout in ("local", "global"):
            for n in qubits:
                for L in depths:
                    g = grad_samples(n, L, readout, n_samples, seed=0, init=init)
                    var = g.var(axis=0).mean()  # variance over draws, averaged over parameters
                    rows.append({"init": init, "readout": readout, "n_qubits": n, "n_layers": L,
                                 "grad_var": var, "grad_mean_abs": np.abs(g).mean(),
                                 "n_samples": n_samples})
                    print(f"  {init:<7} {readout:<6} n={n:<2} L={L}  "
                          f"mean Var[dC/dtheta]={var:.2e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(s.out("gradients"), index=False)
    print(f"\nWall-clock time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
