"""Public application datasets with local, checksum-verified download caches.

Raw archives are never unpacked onto the filesystem. Dataset facts and parsing
are kept separate from preprocessing, which is fitted by evaluate.py only.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from data import load_d1

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "secom": {
        "url": "https://archive.ics.uci.edu/static/public/179/secom.zip",
        "source": "https://archive.ics.uci.edu/dataset/179/secom",
        "sha256": "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e",
    },
    "scania": {
        "url": "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
        "source": "https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks",
        "sha256": "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89",
    },
}


@dataclass
class ApplicationData:
    name: str
    X: np.ndarray
    y: np.ndarray
    metadata: dict
    timestamps: np.ndarray | None = None
    official_train_count: int | None = None


def fetch_archive(name: str, cache_dir: Path | str | None = None, *, download=True) -> Path:
    source = SOURCES[name]
    cache = Path(cache_dir) if cache_dir is not None else ROOT / ".data"
    path = cache / f"{name}.zip"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Run python -m experiments.applications --download-only")
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(source["url"], timeout=90) as response:
            content = response.read()
        actual = hashlib.sha256(content).hexdigest()
        if source["sha256"] is not None and actual != source["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name}: {actual}")
        # Write only after a complete, valid response; no partial archive is cached.
        with ZipFile(BytesIO(content)) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"corrupt source archive: {name}")
        path.write_bytes(content)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if source["sha256"] is not None and actual != source["sha256"]:
        raise ValueError(f"Cached checksum mismatch for {name}: {actual}")
    return path


def _archive_member(archive, filename):
    names = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == filename]
    if len(names) != 1:
        raise ValueError(f"expected one archive member named {filename}")
    return archive.read(names[0])


def load_application(name: str, cache_dir=None, *, download=True) -> ApplicationData:
    if name == "clinical":
        X, y = load_d1()
        return ApplicationData(name, X, y, {
            "source": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
            "positive_label": "malignant", "negative_label": "benign",
            "use_case": "retrospective pathology review prioritization",
            "limitation": "single historical dataset; no external clinical validation",
        })
    path = fetch_archive(name, cache_dir, download=download)
    metadata = {**SOURCES[name], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with ZipFile(path) as archive:
        if name == "secom":
            X = np.loadtxt(BytesIO(_archive_member(archive, "secom.data")))
            labels = pd.read_csv(StringIO(_archive_member(archive, "secom_labels.data").decode()),
                                 sep=r"\s+", header=None, names=["label", "timestamp"])
            timestamps = pd.to_datetime(labels.timestamp, format="%d/%m/%Y %H:%M:%S")
            order = np.argsort(timestamps.to_numpy(), kind="stable")
            y = labels.label.to_numpy(dtype=int)
            if X.shape != (1567, 590) or np.sum(y == 1) != 104:
                raise ValueError("SECOM schema differs from the pinned source")
            metadata.update(positive_label="failed line test", negative_label="passed line test",
                            use_case="production quality inspection prioritization",
                            feature_count_note="590 measured columns; UCI metadata lists 591",
                            limitation="anonymized sensors; no causal or lead-time claim")
            return ApplicationData(name, X[order], y[order], metadata, timestamps.to_numpy()[order])
        if name != "scania":
            raise ValueError(f"unknown application: {name}")
        frames = [parse_scania_csv(_archive_member(archive, f"aps_failure_{part}_set.csv"))
                  for part in ("training", "test")]
        if len(frames[0]) != 60000 or len(frames[1]) != 16000:
            raise ValueError("Scania official split differs from the pinned source")
        if list(frames[0].columns) != list(frames[1].columns):
            raise ValueError("Scania training and test schemas differ")
        frame = pd.concat(frames, ignore_index=True)
        if not frame["class"].isin(["pos", "neg"]).all():
            raise ValueError("unknown Scania class")
        y = np.where(frame.pop("class") == "pos", 1, -1)
        metadata.update(positive_label="APS-related fault", negative_label="other fault",
                        use_case="workshop fault diagnosis and repair routing",
                        fp_cost=10, fn_cost=500, cost_units="benchmark units, not currency",
                        limitation="fault-source diagnosis, not a time-to-failure forecast")
        return ApplicationData(name, frame.to_numpy(dtype=float), y, metadata,
                               official_train_count=len(frames[0]))


def parse_scania_csv(content: bytes) -> pd.DataFrame:
    """Skip the source's un-commented GPL preamble and tolerate its CRCRLF lines."""
    normalized = content.replace(b"\r\r\n", b"\n").replace(b"\r\n", b"\n")
    lines = normalized.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.startswith(b"class,")]
    if len(headers) != 1:
        raise ValueError("Scania CSV must have one class header after its license preamble")
    return pd.read_csv(BytesIO(b"".join(lines[headers[0]:])), na_values="na", skipinitialspace=True)


def application_preprocessor(n_components: int | None = None) -> Pipeline:
    """Fit imputation, constant removal and representation on training rows only."""
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
             ("constant", VarianceThreshold()), ("scale", StandardScaler())]
    if n_components is not None:
        if not 1 <= n_components <= 10:
            raise ValueError("quantum application representations use 1 to 10 components")
        steps.extend([("pca", PCA(n_components=n_components, svd_solver="full")),
                      ("angle", MinMaxScaler(feature_range=(0, np.pi), clip=True))])
    return Pipeline(steps)
