# The Data Spectrum: when does a quantum classifier earn its keep?

We compare small simulated quantum classifiers with classical models on medical records, circuit-generated data, spin-chain states, industrial decisions and images. In every case a classical model did as well or better, so we found no general quantum advantage.

[4-page report](report/submission.pdf) | [Slides](slides/presentation.pdf) | [Evidence for each hypothesis](results/hypotheses.md)

The report and slides were corrected for wording in December 2026. The version prepared for the competition is at commit [5af475c](https://github.com/mmohamedkhaled/Q-Horizon-2026/commit/5af475ce2e1b74357a05b78c2746b074183bbc70).

## Key findings

Accuracies are means over 15 test runs (5 for the grid search).

- **On medical data, the models tie or the trained circuit (VQC) trails slightly.** With 4 features, classical models score 95.5% to 96.1%, the quantum kernel 95.9% and the VQC 94.5% ([silver_d1.csv](results/silver_d1.csv)). No quantum vs classical difference is significant ([corrected_tests.csv](results/significance/corrected_tests.csv)). Caveat: one dataset, 569 patients.
- **A linear model on 81 Fourier terms reproduces the trained 4-qubit, angle-encoded circuit**, with R² = 1.000 on held-out data ([gold_fourier_copy.csv](results/gold_fourier_copy.csv)). This confirms known theory ([Schuld, Sweke and Meyer, 2021](https://arxiv.org/abs/2008.08605)). Caveat: not for ZZ encoding.
- **On circuit-generated data with 2 features, the ZZ quantum kernel gets 100% and the RBF SVM 83.3%** ([silver_d2.csv](results/silver_d2.csv)). It wins all 15 paired runs, but this is not significant after correction (Holm p = 0.051). Caveat: the RBF SVM reaches about 92% with a full grid search ([check_d2_standardization.csv](results/check_d2_standardization.csv)), and a classical model with density matrix features also gets 100% ([d2_metrics.csv](results/kernel_audit/d2_metrics.csv)).
- **No general quantum advantage was found.** Caveat: this does not rule one out elsewhere.

![Figure 1: accuracy of every core model on the medical data and the circuit-generated data](figures/fig1_headline_grid.png)

## Hypotheses and verdicts

Initial hypotheses, written 2026-11-11 and committed together with the first results. D1 is medical data, D2 circuit-generated data, D3 spin-chain states.

| | Hypothesis | Verdict | Main evidence |
| --- | --- | --- | --- |
| H1 | Classical models match or beat quantum ones on D1 | Supported | 95.5% to 96.1% classical, 95.9% quantum kernel, 94.5% VQC; no difference is significant |
| H2 | The quantum kernel beats the RBF kernel on D2 | Supported | 100% vs 83.3% (2 features, Holm p = 0.051), 100% vs 51.8% (3 features, Holm p < 0.001) |
| H3 | Entangling (ZZ) encoding matters a lot on D2 and barely on D1 | Half right | It also mattered on D1: VQC 65.2% with ZZ, 94.5% with angle encoding |
| H4 | Accuracy rises with depth, then falls | Not supported | It rose from 67.8% to 91.1% over depths 1 to 4 and never fell |
| H5 | A classical model on the circuit's Fourier terms matches the VQC on D1 | Supported | 96.0% vs 94.5% when both are trained on the labels |
| H6 | On D3, the quantum network needs fewer copies of each state | Not supported | At 64 copies: 100% classical, 97.5% quantum |

## Follow up analyses

Four later analyses cover kernel geometry, kernel concentration, corrected significance tests and gate-level noise. Their [predictions](docs/preregistration_extra.md) were committed before their results, but after the main results were known. One amendment was made after a smoke test. Some predictions failed ([all verdicts](docs/extra_analyses.md)). This work is not in the submitted competition report.

## Scope

Everything is simulated. Classifiers use at most 8 qubits; 10 qubits appear only in side checks (gradients, kernel audit, kernel concentration, QBoost bonus). Extensions cover [practical decisions](docs/applications.md) and [Fashion-MNIST images](docs/fashion.md).

## Team and contributions

Team sudo win --prize, Q Horizon 2026 Quantum Computing Competition.

- **Mohamed Khaled** (Core study and follow up analyses): Datasets, core quantum and classical models, evaluation protocol, the D1, D2 and D3 experiments, Fourier analysis, QBoost bonus, figures, and the first full version of the report and slides. Follow up analyses: kernel geometry and concentration, corrected significance tests and gate-level noise.
- **Mohamed Anan** (Applications and comparative evaluation): Application benchmarks and decision policies, the Fashion-MNIST QCNN study, classical density and kernel equivalence audits, simulated quantum verification, and final submission packaging and validation.
- **Bavly Peter** (Quantum model improvements and ablations): VQC loss and decision threshold, ZZ input scale tuning, the scale ablation, the Fourier comparison with a tuned scale, the application code audit, and regression tests.
- **Ziad Eliwa** (Presentation): Presentation delivery.

Code contributions are summarised from the git history, which does not record presentation work. AI tools were used throughout; see below.

## AI use

The team chose the research question and the direction of the study, starting from a first idea (QBoost) and a planning chat with Claude Code. Claude Code and Codex wrote most of the code and helped with debugging, experiment planning and automation, figures, documentation and draft text. The [full log](docs/ai_usage_log.md) lists what they produced and what was changed or rejected.

## Install, test and reproduce

Use Python 3.12. Run the first line for your system, then the rest.

```bash
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1      # Windows PowerShell
python3.12 -m venv .venv && source .venv/bin/activate   # macOS or Linux

pip install -r requirements.txt
python -m pytest -q                      # 109 passed
python build_submission.py --check       # quoted headline numbers match results/
python -m experiments.bronze_d1 --quick  # fast smoke run, writes only to results/tmp/
python make_figures.py                   # redraw the core figures from results/
```

Full runs overwrite files in `results/`, so use a copy. Times are for one laptop CPU core.

| Script (`python -m experiments.<name>`) | What it tests | Full run |
| --- | --- | --- |
| `bronze_d1` | First working pipeline on D1 | 1 min |
| `silver_d1` | Every core model on D1, with learning curves (H1) | 35 min |
| `silver_d2` | Every core model on D2, with learning curves (H2) | 7 min |
| `gold_encodings` | Angle, ZZ and re-uploading encodings (H3) | 32 min |
| `gold_depth` | Depth and entanglement pattern (H4) | 15 min |
| `gold_gradients` | Gradient size against qubits and depth (H4) | 4 min |
| `gold_noise` | Shots and a noise model | 10 min |
| `ablation_scale` | Input scale tuned or fixed at 1 (H3) | 85 min |
| `gold_fourier` | Classical copy of the VQC (H5) | 5 min |
| `gold_fourier_scaled` | Fourier model with a tuned input scale (H5) | under 1 min |
| `stretch_d3` | Quantum network against classical measurements (H6) | 6 min |
| `bonus_qboost` | QBoost with QAOA against brute force and AdaBoost | 3 min |
| `check_d2_standardization` | Fairness check for classical models on D2 | under 1 min |
| `check_vqc_threshold` | Effect of the VQC decision threshold | under 1 min |
| `kernel_geometry` | Follow up: kernel geometry, and concentration from 2 to 10 qubits | 3 min |
| `significance` | Follow up: corrected tests and compute cost, no training | under 1 min |
| `gate_noise` | Follow up: noise after every gate, and compiled circuit sizes | 9 min |
| `audit_application_code` | Saved application results still match the current model code | 6 min |

## Repository layout

```
data.py, evaluate.py                     datasets and the shared evaluation protocol
models_quantum.py, models_classical.py   VQC, quantum kernel, QCNN and the classical models
experiments/, results/, figures/         one script per experiment, its saved output, the plots
application_*.py, fashion_*.py           the two extensions
notebook.ipynb, application_demo.ipynb   core results; replay of one inspection decision
docs/, PROJECT_PLAN.md                   design choices, derivations, follow up analyses, AI log; plan
report/, slides/, tests/                 report and slides with their HTML sources; tests
```

## Limits

- Small datasets; D2 is built to favour quantum models.
- Model changes followed the first results, so the main study is exploratory.
- The application data has no external validation.

## License

[MIT](LICENSE), except `fashion_models.py`, which adapts the QCNN of [Hur, Kim and Park](docs/third_party/QCNN_NOTICE.md) under [Apache-2.0](docs/third_party/QCNN_LICENSE.txt).
