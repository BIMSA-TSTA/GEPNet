"""Small shared identity helpers for the FIP HSSI stages."""

from __future__ import annotations

import hashlib

import numpy as np


def cluster_fingerprint(values: np.ndarray) -> str:
    normalized = np.asarray(values).astype(str).tolist()
    return hashlib.sha256("\n".join(sorted(normalized)).encode("utf-8")).hexdigest()
