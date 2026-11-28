r"""Build the competition deliverables: report/submission.pdf and slides/presentation.pdf.

    python build_submission.py            # build both; warn about unfilled [TEAM] fields
    python build_submission.py --final    # also fail if any [TEAM] field is still unfilled
    python build_submission.py --check    # only verify the quoted numbers, no PDF

Sources are report/submission.html and slides/slides.html. The builder
1. fills {{TEAM_NAME}}-style fields from submission_metadata.json (see the example file),
2. checks selected headline numbers the documents quote against the saved results in results/,
   so the PDFs cannot drift from the data,
3. prints each page with a headless Chrome or Edge (set BROWSER to override), and
4. checks the page counts (report: at most 4 pages; slides: the expected count).

It never trains or tunes anything. The application-only appendix is built separately by
make_application_report.py.
"""

from __future__ import annotations

import argparse
import html
from html.parser import HTMLParser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TODO = '<span class="todo">[TEAM: {}]</span>'
REPORT_MAX_PAGES = 4
SLIDE_COUNT = 8  # 7 timed slides + 1 backup
REPOSITORY_URL = "https://github.com/mmohamedkhaled/Q-Horizon-2026"


# ----------------------------------------------------------------------------- metadata

def load_metadata(path: Path | None = None) -> dict:
    if path is None:
        private = ROOT / "submission_metadata.json"
        public = ROOT / "submission/team_public.json"
        path = private if private.exists() else public
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Team metadata must be a JSON object")
    return {"repository_url": REPOSITORY_URL, **data}


def metadata_errors(meta: dict) -> list[str]:
    """Reject missing identities and example text; never infer human contributions."""
    errors = []
    examples = ("your registered team name", "member name", "your-team", "your-repository",
                "actual contribution and verification performed", "short role, e.g.",
                "one or two sentences, in your own words", "[team")

    def required(value, label):
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{label}: required")
        elif value.strip().casefold() in {"tbd", "todo", "pending", "placeholder"} or any(example in value.casefold() for example in examples):
            errors.append(f"{label}: replace example/placeholder text")

    for key in ("team_name", "repository_url", "ai_review"):
        required(meta.get(key), key)
    url = meta.get("repository_url", "")
    if isinstance(url, str) and url.strip():
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.netloc == "example.org":
            errors.append("repository_url: use the actual HTTPS repository link")
    members = meta.get("members")
    if not isinstance(members, list) or not 1 <= len(members) <= 4:
        errors.append("members: supply 1 to 4 registered members")
        return errors
    names = []
    for i, member in enumerate(members):
        if not isinstance(member, dict):
            errors.append(f"members[{i}]: expected an object")
            continue
        for key in ("name", "role", "contribution"):
            required(member.get(key), f"members[{i}].{key}")
        if isinstance(member.get("name"), str):
            names.append(member["name"].strip().casefold())
    if len(names) != len(set(names)):
        errors.append("members: names must identify distinct registered people")
    return errors


def fields(meta: dict) -> dict[str, str]:
    """Map each {{FIELD}} to escaped HTML; missing values become visible [TEAM] markers."""
    raw_members = meta.get("members", [])
    raw_members = raw_members if isinstance(raw_members, list) else []
    members = [m for m in raw_members if isinstance(m, dict) and m.get("name")]
    esc = html.escape
    out = {
        "TEAM_NAME": esc(meta["team_name"]) if meta.get("team_name") else TODO.format("team name"),
        "MEMBER_NAMES": esc(", ".join(m["name"] for m in members)) if members else TODO.format("member names"),
        "REPOSITORY_URL": esc(meta["repository_url"]) if meta.get("repository_url") else TODO.format("judge-accessible repository URL"),
        "AI_REVIEW": esc(meta["ai_review"]) if meta.get("ai_review") else TODO.format(
            "one or two sentences on what you checked, changed or rejected in the AI output yourselves"),
    }
    if members and len(members) == len(raw_members) and all(m.get("contribution") for m in members):
        out["CONTRIBUTIONS"] = " ".join(
            f"<b>{esc(m['name'])}</b>{' (' + esc(m['role']) + ')' if m.get('role') else ''}: {esc(m['contribution'])}"
            for m in members)
    else:
        out["CONTRIBUTIONS"] = TODO.format("name, role and actual contribution of each member")
    return out


def fill(text: str, values: dict[str, str]) -> str:
    def sub(match):
        key = match.group(1)
        if key not in values:
            raise KeyError(f"Unknown template field {{{{{key}}}}}")
        return values[key]
    return re.sub(r"\{\{([A-Z_]+)\}\}", sub, text)


# ----------------------------------------------------------------------------- numbers

def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def mean_acc(df: pd.DataFrame, **where) -> float:
    for key, value in where.items():
        df = df[df[key] == value]
    if df.empty:
        raise ValueError(f"No rows for {where}")
    return float(df.accuracy.mean())


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv")


def number_claims() -> dict[str, list[tuple[str, str]]]:
    """Return {document: [(label, exact text that must appear in its HTML source)]}.

    Each expected text puts a freshly computed number in the context where the document
    quotes it, so a stale or mistyped number fails the build.
    """
    s1, s2 = read("silver_d1"), read("silver_d2")
    enc, abl, sc = read("gold_encodings"), read("ablation_scale"), read("scale_all_encodings")
    fa, fs, fc = read("gold_fourier_accuracy"), read("gold_fourier_scaled"), read("gold_fourier_copy")
    depth, noise, d3 = read("gold_depth"), read("gold_noise"), read("stretch_d3")
    audit = pd.read_csv(RESULTS / "kernel_audit/d2_metrics.csv")
    fashion = pd.read_csv(RESULTS / "fashion_repeats/metrics.csv")
    fashion_cmp = pd.read_csv(RESULTS / "fashion_repeats/repeated_comparison.csv").set_index("label_budget")

    d1 = {m: mean_acc(s1, n_features=4, model=m) for m in s1.model.unique()}
    d1_8 = {m: mean_acc(s1, n_features=8, model=m) for m in s1.model.unique()}
    classical = ("logistic_regression", "svm_rbf", "mlp_matched")
    d2 = {(n, m): mean_acc(s2, n_features=n, model=m) for n in (2, 3) for m in s2.model.unique()}
    vqc_angle = mean_acc(enc, dataset="D1", model="vqc_angle")
    vqc_zz_tuned = mean_acc(enc, dataset="D1", model="vqc_zz")
    vqc_zz_scale1 = mean_acc(abl, dataset="D1", model="vqc_zz")
    d2_angle = sorted(round(100 * mean_acc(enc, dataset="D2", model=m)) for m in ("vqc_angle", "qkernel_angle"))
    fourier = mean_acc(fa, dataset="D1", model="fourier_angle")
    fourier_scaled = mean_acc(fs, dataset="D1", model="fourier_angle")
    vqc_scaled = mean_acc(sc, dataset="D1", model="vqc_angle")
    r2 = fc[(fc.dataset == "D1") & (fc.encoding == "angle")].r2_test.mean()
    ring = [mean_acc(depth, dataset="D1", model="vqc_angle", entanglement="ring", n_layers=k) for k in (1, 2, 3, 4)]
    exact = noise[noise.eval_mode == "exact"].groupby(["dataset", "model"]).accuracy.mean()
    noisy = noise[noise.eval_mode != "exact"].groupby(["dataset", "model", "eval_mode"]).accuracy.mean()
    noise_drop = max(0.0, float((exact - noisy.groupby(level=[0, 1]).min()).max()))
    d3_cv = lambda m, c: mean_acc(d3, test_set="cv_fold", model=m, n_copies=c)
    d3_crit = lambda m, c: mean_acc(d3, test_set="critical", model=m, n_copies=c)
    aud = audit.groupby(["n_features", "model"]).accuracy.mean()

    from make_application_report import load_results, primary_table  # noqa: E402 (heavy import)
    apps = {name: primary_table(name, metrics) for name, (_, metrics, _) in load_results(RESULTS / "applications").items()}
    rec = lambda m: pct(apps["clinical"].loc[m, "recall"])
    cap = lambda m: pct(apps["secom"].loc[m, "recall"])
    cost = lambda m: f"{apps['scania'].loc[m, 'cost_per_case'] * 1000:,.0f}"
    truck = apps["scania"].cost_per_case
    less = lambda m: f"{round(100 * (1 - truck[m] / truck['vqc_angle']))}%"
    clinical_recall = apps["clinical"].recall

    fm = fashion.groupby(["model", "label_budget"]).accuracy.agg(["mean", "std"])
    f = lambda m, b: pct(fm.loc[(m, b), "mean"])
    fsd = lambda m, b: f"{100 * fm.loc[(m, b), 'std']:.1f}"
    iv = lambda b: (f"&minus;{abs(100 * fashion_cmp.loc[b, 'seed_interval_low']):.1f} to "
                    f"+{100 * fashion_cmp.loc[b, 'seed_interval_high']:.1f}")
    wins = [int(fashion_cmp.loc[b, "qcnn_wins"]) for b in (50, 200, 1000)]

    row = lambda label, *cells: f"<td>{label}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells)

    report = [
        ("D1 classical range, kernel, VQC (4 features)",
         f"Classical {pct(min(d1[m] for m in classical))} to {pct(max(d1[m] for m in classical))}; "
         f"quantum kernel {pct(d1['qkernel_angle'])}; VQC {pct(d1['vqc_angle'])} (4 features)"),
        ("D1 8 features", f"8 features: classical up to {pct(max(d1_8[m] for m in classical))}, VQC {pct(d1_8['vqc_angle'])}"),
        ("D2 kernel vs RBF", f"{pct(d2[2, 'qkernel_zz'])} vs {pct(d2[2, 'svm_rbf'])} (2 features) and "
                             f"{pct(d2[3, 'qkernel_zz'])} vs {pct(d2[3, 'svm_rbf'])} (3 features"),
        ("Box: D2 headline", f"100% vs {pct(d2[2, 'svm_rbf'])} for an RBF SVM"),
        ("Box: Fourier vs VQC", f"scores {pct(fourier)} against the VQC's {pct(vqc_angle)}"),
        ("Box and H5: R2", f"(R&sup2; = {r2:.3f})"),
        ("H3 D2 angle", f"ZZ 100% vs angle {d2_angle[0]}% to {d2_angle[1]}%"),
        ("H3 D1", f"VQC {pct(vqc_zz_scale1)} with ZZ vs {pct(vqc_angle)} with angle; tuning an input scale recovers {pct(vqc_zz_tuned)}"),
        ("H4 depth", ", ".join(pct(a) for a in ring) + " at depths 1&ndash;4"),
        ("H4 noise", f"Shots and noise cost &le; {100 * noise_drop:.1f} points"),
        ("H5 twins", f"trained on its own: {pct(fourier)} vs {pct(vqc_angle)}, and {pct(fourier_scaled)} vs {pct(vqc_scaled)} when both tune"),
        ("H6", f"{pct(d3_cv('classical_physics_logreg', 64))} vs {pct(d3_cv('qcnn', 64))} at 64 copies; near the transition "
               f"{pct(d3_crit('classical_physics_logreg', 1024))} vs {pct(d3_crit('qcnn', 1024))} at 1,024"),
        ("Ring depth 1", f"the VQC falls to {pct(ring[0])}"),
        ("Section 5 Fourier", f"trained directly on labels it scores {pct(fourier)} against {pct(vqc_angle)}"),
        ("Section 5 ZZ on D1", f"The same encoding hurts on D1 ({pct(vqc_zz_scale1)})"),
        ("D2 audit", f"the ZZ kernel still scores {pct(min(aud[2, 'qkernel_zz'], aud[3, 'qkernel_zz']))}"),
        ("D2 audit RBF", f"against {pct(aud[2, 'svm_rbf'])} and {pct(aud[3, 'svm_rbf'])} for the RBF SVM"),
        ("D2 audit density", "so does a classical model" if min(aud[2, "density_classical"], aud[3, "density_classical"]) == 1.0 else "MISMATCH"),
        ("App row VQC", row("Quantum VQC", rec("vqc_angle"), cap("vqc_angle"), cost("vqc_angle"))),
        ("App row kernel", row("Quantum kernel, angle encoding", rec("qkernel_angle"), cap("qkernel_angle"), cost("qkernel_angle"))),
        ("App row twin", row("Classical twin: Fourier kernel (equals the quantum kernel)", rec("fourier_kernel_l1"),
                             cap("fourier_kernel_l1"), cost("fourier_kernel_l1"))),
        ("App row MLP", row("Matched-size MLP", rec("mlp_matched"), cap("mlp_matched"), cost("mlp_matched"))),
        ("App row logistic", row("Logistic regression", rec("logreg_pca"), cap("logreg_pca"), cost("logreg_pca"))),
        ("App row logistic all", row("Logistic regression, full-data reference", rec("logreg_full"), cap("logreg_full"), cost("logreg_full"))),
        ("App row boosting all", row("Boosting, full-data reference", rec("boost_full"), cap("boost_full"), cost("boost_full"))),
        ("Pathology range", f"every model lands between {pct(clinical_recall.min())} and {pct(clinical_recall.max())} recall"),
        ("Truck savings", f"the matched MLP costs {less('mlp_matched')} less and all-feature models "
                          f"{less('logreg_full')[:-1]}% to {less('boost_full')} less"),
        ("Fashion wins", f"won {wins[0]}, {wins[1]} and {wins[2]} of 10 paired runs"),
        ("Fashion intervals", f"are {iv(50)}, {iv(200)} and {iv(1000)} points"),
        ("Fashion QCNN", row("Quantum QCNN, 45 parameters", *(f"{f('qcnn', b)} (&plusmn; {fsd('qcnn', b)})" for b in (50, 200, 1000)))),
        ("Fashion CNN", row("Matched CNN, 44 parameters", *(f"{f('cnn_matched', b)} (&plusmn; {fsd('cnn_matched', b)})" for b in (50, 200, 1000)))),
        ("Fashion MLP", row("Matched MLP, 41 parameters", *(f("mlp_matched", b) for b in (50, 200, 1000)))),
        ("Fashion logistic", row("Logistic regression", *(f("logistic", b) for b in (50, 200, 1000)))),
        ("Fashion RBF", row("RBF SVM", *(f("rbf_svm", b) for b in (50, 200, 1000)))),
        ("Fashion angle kernel", row("Angle-kernel SVM (the quantum kernel's exact classical formula)", *(f("angle_kernel", b) for b in (50, 200, 1000)))),
        ("Fashion pixels", row("RBF SVM on all 784 pixels (more information; reference only)", *(f("pixel_rbf_svm", b) for b in (50, 200, 1000)))),
    ]
    slides = [
        ("Slide D1 grid", f"{pct(fourier)}</b> vs VQC <b>{pct(vqc_angle)}</b>"),
        ("Slide D2", f"RBF SVM <b>{pct(d2[2, 'svm_rbf'])}</b>"),
        ("Slide D2 audit", f"RBF SVM {pct(aud[2, 'svm_rbf'])}"),
        ("Slide ZZ on D1", f"ZZ on medical data: <b>{pct(vqc_zz_scale1)}</b>"),
        ("Slide D3", f"{pct(d3_crit('classical_physics_logreg', 1024))} vs {pct(d3_crit('qcnn', 1024))}"),
        ("Slide truck", f"VQC {cost('vqc_angle')}, matched MLP {cost('mlp_matched')}, all-feature boosting {cost('boost_full')}"),
        ("Slide Fashion QCNN", row("Quantum QCNN", *(f("qcnn", b) for b in (50, 200, 1000)))),
        ("Slide Fashion CNN", row("Matched CNN", *(f("cnn_matched", b) for b in (50, 200, 1000)))),
        ("Slide Fashion MLP", row("Matched MLP", *(f("mlp_matched", b) for b in (50, 200, 1000)))),
        ("Slide Fashion RBF", row("RBF SVM", *(f("rbf_svm", b) for b in (50, 200, 1000)))),
    ]
    return {"report/submission.html": report, "slides/slides.html": slides}


def check_numbers(only: set[str] | None = None) -> list[str]:
    failures = []
    for doc, claims in number_claims().items():
        if only and doc not in only:
            continue
        if not (ROOT / doc).exists():
            failures.append(f"Missing required source: {doc}")
            continue
        source = (ROOT / doc).read_text(encoding="utf-8")
        for label, expected in claims:
            if expected not in source:
                failures.append(f"{doc}: {label}: expected text not found:\n      {expected}")
        print(f"Checked {len(claims)} quoted numbers in {doc}")
    return failures


def check_assets() -> list[str]:
    failures = []

    class Images(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "img":
                src = dict(attrs).get("src", "")
                if not src or urlparse(src).scheme or not (ROOT / src).is_file():
                    failures.append(f"Missing or nonlocal image asset: {src}")

    for name in ("report/submission.html", "slides/slides.html"):
        path = ROOT / name
        if path.exists():
            Images().feed(path.read_text(encoding="utf-8"))
    return failures


# ----------------------------------------------------------------------------- printing

def find_browser() -> str:
    candidates = [os.environ.get("BROWSER", "")]
    candidates += [shutil.which(n) or "" for n in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge")]
    candidates += [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("No Chrome or Edge found; set the BROWSER environment variable to its executable.")


def page_count(pdf: Path) -> int:
    data = pdf.read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?!s)", data))


def print_pdf(source: Path, target: Path, values: dict[str, str], browser: str) -> int:
    text = fill(source.read_text(encoding="utf-8"), values)
    base = f'<base href="{ROOT.as_uri()}/">'
    text = text.replace("<head>", "<head>\n" + base, 1)
    scratch = ROOT / "artifacts" / "submission_build"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        assert Path(tmp).resolve().is_relative_to(scratch.resolve())
        page = Path(tmp) / "page.html"
        page.write_text(text, encoding="utf-8")
        out = Path(tmp) / "out.pdf"
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               "--print-to-pdf-no-header", "--allow-file-access-from-files",
               f"--user-data-dir={Path(tmp) / 'profile'}", f"--print-to-pdf={out}", page.as_uri()]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        if not out.exists():
            raise RuntimeError(f"Browser did not write {out}")
        pages = page_count(out)
        if pages < 1:
            raise RuntimeError("Browser output contains no identifiable PDF pages")
        shutil.copyfile(out, target)
    return pages


# ----------------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="fail if any [TEAM] field is unfilled")
    parser.add_argument("--check", action="store_true", help="only verify quoted numbers")
    parser.add_argument("--metadata", type=Path, help="team metadata JSON (default: submission_metadata.json)")
    parser.add_argument("--out-dir", type=Path, help="write the PDFs here instead of report/ and slides/ (for previews)")
    args = parser.parse_args()

    failures = check_numbers() + check_assets()
    if failures:
        print("Quoted numbers do not match the saved results:\n  " + "\n  ".join(failures))
        return 1
    meta = load_metadata(args.metadata)
    errors = metadata_errors(meta)
    if args.final and errors:
        print("ERROR: Complete the actual team metadata before finalizing:\n  " + "\n  ".join(errors))
        return 1
    if args.check:
        print("Selected headline numbers and image assets match the saved sources.")
        return 0

    values = fields(meta)
    missing = [k for k, v in values.items() if "[TEAM:" in v]
    if missing:
        message = "Unfilled team fields (complete submission_metadata.json): " + ", ".join(missing)
        if args.final:
            print("ERROR: " + message)
            return 1
        print("WARNING: " + message + ". They appear highlighted in the PDFs.")

    browser = find_browser()
    report_pdf = (args.out_dir or ROOT / "report") / "submission.pdf"
    slides_pdf = (args.out_dir or ROOT / "slides") / "presentation.pdf"
    report_pdf.parent.mkdir(parents=True, exist_ok=True)
    slides_pdf.parent.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / "artifacts" / "submission_build"
    scratch.mkdir(parents=True, exist_ok=True)
    # Validate BOTH deliverables before replacing either existing PDF.
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        staging = Path(temp)
        assert staging.resolve().is_relative_to(scratch.resolve())
        staged_report, staged_slides = staging / "submission.pdf", staging / "presentation.pdf"
        report_pages = print_pdf(ROOT / "report/submission.html", staged_report, values, browser)
        slide_pages = print_pdf(ROOT / "slides/slides.html", staged_slides, values, browser)
        if report_pages > REPORT_MAX_PAGES:
            print(f"ERROR: report has {report_pages} pages (limit {REPORT_MAX_PAGES}); previous PDFs preserved.")
            return 1
        if slide_pages != SLIDE_COUNT:
            print(f"ERROR: expected {SLIDE_COUNT} slides, got {slide_pages}; previous PDFs preserved.")
            return 1
        shutil.copyfile(staged_report, report_pdf)
        shutil.copyfile(staged_slides, slides_pdf)
    print(f"Wrote {report_pdf} ({report_pages} pages)")
    print(f"Wrote {slides_pdf} ({slide_pages} slides)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
