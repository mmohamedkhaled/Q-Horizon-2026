# AI assistance

Claude Code and Codex were used for code generation, debugging, experiment
planning and automation, figures, documentation and draft text. This summary
records the main areas of assistance and development checks.

| Area | Assistance | Recorded checks and changes |
| --- | --- | --- |
| Core study | Data loaders, quantum/classical models, evaluation and experiment scripts | Shared splits, training-only preprocessing and validation-selected settings |
| Encodings and training | Angle, ZZ and re-uploading experiments; loss, threshold and input-scale options | D2 scaling correction, MLP stability correction and controlled scale ablations |
| Classical equivalents | Fourier models, implicit kernels and density-feature controls | Circuit-copy diagnostics, equivalent-kernel checks and deduplicated D2 comparisons |
| Applications | Pathology, manufacturing and truck-fault benchmarks | Separate calibration, operational policies, frozen manifests and per-case predictions |
| Fashion-MNIST | QCNN and classical controls; ten-run comparison | Identical inputs/splits, retained pilot results and paired uncertainty |
| Reproducibility | Tests, checkpoints, result checks and PDF build tooling | Source/prediction hashes, numerical regression checks and page limits |
| Communication | Figures, report, slides and speaker-note drafts | Headline values checked against saved outputs and final PDF layout inspected |

Model-development changes following initial results and the expanded
Fashion-MNIST study are described as exploratory. Original outputs and
pre-fix results are retained in the repository. Code and result provenance is
available in the commit history and saved experiment manifests.
