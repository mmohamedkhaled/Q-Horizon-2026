"""Validate and assemble the final submission without training any models.

    python prepare_submission.py --audit-only
    python prepare_submission.py                 # checked draft PDFs
    python prepare_submission.py --final         # requires real team metadata; creates ZIP

No upload, email, repository visibility change or experiment is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

import numpy as np
import pandas as pd

import build_submission as build

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "submission"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_fashion():
    """Check all cases/checksums, not just the already aggregated tables."""
    root = ROOT / "results/fashion_repeats"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if config["seeds"] != list(range(10)) or config["sizes"] != [50, 200, 1000] or config["steps"] != 200:
        raise ValueError("Unexpected frozen Fashion-MNIST configuration")
    if len(config["models"]) != 7:
        raise ValueError("All seven Fashion-MNIST baselines must be retained")
    for name, expected in manifest["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Fashion training source changed: {name}")
    metrics = pd.read_csv(root / "metrics.csv")
    if len(metrics) != 210 or metrics.duplicated(["seed", "label_budget", "model"]).any():
        raise ValueError("Fashion metrics must contain 210 distinct completed model runs")
    rows = 0
    shared_ids = None
    for seed in config["seeds"]:
        for budget in config["sizes"]:
            folder = root / f"seed_{seed}" / f"budget_{budget}"
            with np.load(folder / "split.npz", allow_pickle=False) as split:
                fit, validation = split["fit_ids"], split["validation_ids"]
                ids, labels = split["test_ids"], split["test_labels"]
                if len(fit) != budget * 4 // 5 or len(validation) != budget // 5 or set(fit) & set(validation):
                    raise ValueError(f"Invalid fitting/validation split: {folder}")
                if len(ids) != 2000 or len(np.unique(ids)) != 2000:
                    raise ValueError(f"Unexpected official test cases: {folder}")
                if shared_ids is None:
                    shared_ids = ids.copy(), labels.copy()
                if not np.array_equal(ids, shared_ids[0]) or not np.array_equal(labels, shared_ids[1]):
                    raise ValueError("Fashion test cases differ across runs")
            for name in config["models"]:
                path = folder / f"{name}.npz"
                record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                if (record["model"], record["seed"], record["label_budget"]) != (name, seed, budget):
                    raise ValueError(f"Mislabeled checkpoint: {path}")
                if digest(path) != record["predictions_sha256"]:
                    raise ValueError(f"Damaged predictions: {path}")
                with np.load(path, allow_pickle=False) as saved:
                    if not np.array_equal(saved["test_ids"], ids) or not np.array_equal(saved["test_labels"], labels):
                        raise ValueError(f"Mismatched paired cases: {path}")
                    accuracy = float(np.mean(saved["test_prediction"] == labels))
                value = metrics[(metrics.seed == seed) & (metrics.label_budget == budget) & (metrics.model == name)]
                if len(value) != 1 or abs(accuracy - value.accuracy.iloc[0]) > 1e-12 or abs(accuracy - record["test"]["accuracy"]) > 1e-12:
                    raise ValueError(f"Reported accuracy disagrees with cases: {path}")
                if seed < 3:
                    original = ROOT / "results/fashion_pilot" / f"seed_{seed}" / f"budget_{budget}"
                    for ext in ("json", "npz"):
                        if digest(folder / f"{name}.{ext}") != digest(original / f"{name}.{ext}"):
                            raise ValueError("Original pilot results were replaced")
                rows += 1
    return {"completed_models": rows, "official_test_cases": 2000,
            "all_seeds_paired": True, "original_pilot_preserved": True,
            "checksums_and_training_sources_valid": True}


def run_tests():
    # Each invocation owns a new temporary directory inside the ignored workspace.
    temp = ROOT / "results/tmp" / ("submission_tests_" + uuid.uuid4().hex)
    if not temp.resolve().is_relative_to((ROOT / "results/tmp").resolve()) or temp.exists():
        raise ValueError("Unsafe or reused test temporary directory")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--basetemp", str(temp)], cwd=ROOT, check=True)


def write_status(status):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "validation.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def archive_final(status, meta):
    """Only package validated final PDFs; reject missing or example identities."""
    errors = build.metadata_errors(meta)
    if errors or status.get("build_mode") != "final" or status.get("checks_passed") is not True:
        raise ValueError("Cannot package a draft or incomplete team metadata")
    if status.get("tests") != "passed":
        raise ValueError("Final packaging requires the test suite to pass in this invocation")
    members = "\n".join(f"- {m['name']} — {m['role']}: {m['contribution']}" for m in meta["members"])
    # Student IDs are deliberately not inserted into a public-facing package.
    attribution = f"# {meta['team_name']}\n\n{members}\n\nHuman AI review: {meta['ai_review']}\n"
    (OUTPUT / "TEAM.md").write_text(attribution, encoding="utf-8")
    public = {key: meta[key] for key in ("team_name", "repository_url", "ai_review")}
    public["members"] = [{key: member[key] for key in ("name", "role", "contribution")}
                         for member in meta["members"]]
    (OUTPUT / "team_public.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    include = {"submission.pdf": ROOT / "report/submission.pdf",
               "presentation.pdf": ROOT / "slides/presentation.pdf",
               "speaker_notes.md": ROOT / "slides/speaker_notes.md",
               "README.md": OUTPUT / "README.md", "TEAM.md": OUTPUT / "TEAM.md",
               "team_public.json": OUTPUT / "team_public.json"}
    target = OUTPUT / "final_submission.zip"
    temporary = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in include.items():
            archive.write(path, name)
        # The embedded record describes this successfully closed package. Its
        # checksum is recorded externally to avoid a self-referential hash.
        embedded = {**status, "ready_for_external_submission": True}
        archive.writestr("validation.json", json.dumps(embedded, indent=2) + "\n")
    temporary.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-tests", action="store_true", help="audit/draft only; never allowed for final packaging")
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    if args.final and args.skip_tests:
        parser.error("--final cannot skip tests")
    meta = build.load_metadata(args.metadata)
    errors = build.metadata_errors(meta)
    status = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "build_mode": "final" if args.final else "draft", "checks_passed": False,
              "remaining_metadata": errors,
              "submission_destination": "Not supplied in original brief; team must use the organizer's actual submission link",
              "external_submission_performed": False}
    try:
        issues = build.check_numbers() + build.check_assets()
        if issues:
            raise ValueError("\n".join(issues))
        status["fashion_audit"] = audit_fashion()
        # check_numbers loads and verifies all application manifests/corrections,
        # including the regression audit for the later default-model code changes.
        status["application_manifests_and_corrections"] = "validated by report loader"
        status["headline_checks"] = sum(map(len, build.number_claims().values()))
        if args.final and errors:
            write_status(status)
            print("Final package blocked only by team metadata:\n  " + "\n  ".join(errors))
            return 1
        if not args.skip_tests:
            run_tests()
            status["tests"] = "passed"
        else:
            status["tests"] = "not run in this invocation"
        if not args.audit_only:
            command = [sys.executable, str(ROOT / "build_submission.py")]
            if args.final:
                command.append("--final")
            if args.metadata:
                command.extend(["--metadata", str(args.metadata.resolve())])
            subprocess.run(command, cwd=ROOT, check=True)
            status["pdfs"] = {str(p.relative_to(ROOT)): {"pages": build.page_count(p), "sha256": digest(p)}
                              for p in (ROOT / "report/submission.pdf", ROOT / "slides/presentation.pdf")}
        status["checks_passed"] = True
        status["ready_for_external_submission"] = False
        write_status(status)
        if args.final:
            archive = archive_final(status, meta)
            status["archive"] = {"path": str(archive.relative_to(ROOT)), "sha256": digest(archive)}
            status["ready_for_external_submission"] = True
            write_status(status)
            print(f"Final package: {archive}")
        else:
            print(f"Checked draft. Read {OUTPUT / 'README.md'}")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        status["checks_passed"] = False
        status["ready_for_external_submission"] = False
        status.pop("archive", None)
        status["error"] = str(error)
        write_status(status)
        print(f"Submission validation failed: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
