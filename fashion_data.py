"""Verified Fashion-MNIST IDX sources and training-only PCA angle preparation."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# SHA-256 values published in keras/src/datasets/fashion_mnist.py.
HASHES = {
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
}


def fetch_fashion(cache=None, *, download=False):
    cache = Path(cache) if cache is not None else ROOT / ".data" / "fashion_mnist"
    paths = {}
    for name, expected in HASHES.items():
        path = cache / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}; run python -m experiments.fashion --download-only")
            print(f"Downloading {name}", flush=True)
            with urlopen(BASE + name, timeout=90) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch: {name}")
            cache.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cached checksum mismatch: {path}")
        paths[name] = path
    return paths


def read_idx(path):
    """Reject malformed headers, dimensions and truncated/trailing payloads."""
    content = gzip.decompress(Path(path).read_bytes())
    if len(content) < 8:
        raise ValueError("Truncated IDX header")
    magic, count = struct.unpack(">II", content[:8])
    if magic == 2049:
        shape, offset = (count,), 8
    elif magic == 2051 and len(content) >= 16:
        rows, cols = struct.unpack(">II", content[8:16])
        if (rows, cols) != (28, 28):
            raise ValueError("Expected 28 by 28 Fashion-MNIST images")
        shape, offset = (count, rows * cols), 16
    else:
        raise ValueError("Invalid IDX magic or header")
    if len(content) != offset + int(np.prod(shape)):
        raise ValueError("IDX payload size does not match header")
    return np.frombuffer(content, dtype=np.uint8, offset=offset).reshape(shape)


def load_fashion(cache=None):
    paths = fetch_fashion(cache)
    result = []
    for prefix, count in (("train", 60000), ("t10k", 10000)):
        images = read_idx(paths[f"{prefix}-images-idx3-ubyte.gz"])
        labels = read_idx(paths[f"{prefix}-labels-idx1-ubyte.gz"])
        if len(images) != count or labels.shape != (count,) or not np.isin(labels, range(10)).all():
            raise ValueError("Unexpected Fashion-MNIST split or labels")
        keep = np.flatnonzero(np.isin(labels, [0, 1]))
        result.append((images[keep].astype(float) / 255., labels[keep].astype(int), keep))
    return tuple(result)


def angle_preprocessor(seed=0):
    # Component-wise training ranges. Clip out-of-range held-out values explicitly.
    return make_pipeline(PCA(n_components=8, svd_solver="randomized", random_state=seed),
                         MinMaxScaler(feature_range=(0., np.pi), clip=True))


def budget_indices(y, budget, seed):
    """Balanced, nested fit/validation sets; budget includes BOTH sets' labels.

    All sizes within a seed share disjoint 80/20 pools. No larger-budget fit
    subset can consume a smaller-budget validation observation.
    """
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1} or budget < 20 or budget % 10:
        raise ValueError("Need binary labels and a budget >=20 divisible by 10")
    rng = np.random.default_rng(seed)
    fit, validation = [], []
    for label in (0, 1):
        ids = rng.permutation(np.flatnonzero(y == label))
        cut = int(.8 * len(ids))
        nf, nv = budget * 4 // 10, budget // 10
        if nf > cut or nv > len(ids) - cut:
            raise ValueError("Label budget exceeds balanced available split")
        fit.extend(ids[:nf])
        validation.extend(ids[cut:cut + nv])
    return np.asarray(fit), np.asarray(validation)
