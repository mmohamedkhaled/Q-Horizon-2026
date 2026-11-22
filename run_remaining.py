r"""Resume unfinished application models, then generate the report and slides.

Run from PowerShell:
    .\.venv\Scripts\python.exe -u run_remaining.py

The independent D2 audit and quantum-verification study are already complete.
This command reuses downloaded datasets and completed per-model checkpoints.
"""

from pathlib import Path
import os
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[name] = "1"
    commands = [
        [sys.executable, "-u", "-m", "experiments.applications", "--dataset", "all", "--offline", "--resume"],
        [sys.executable, "-u", "-m", "experiments.correct_angle_kernels", "--dataset", "all"],
        [sys.executable, "-u", "make_application_report.py"],
    ]
    for command in commands:
        print("Running:", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=root, env=environment, check=True)
    print("Complete: report/application_appendix.pdf and slides/application_slides.pdf. "
          "Run build_submission.py to rebuild the competition report and slides.", flush=True)


if __name__ == "__main__":
    main()
