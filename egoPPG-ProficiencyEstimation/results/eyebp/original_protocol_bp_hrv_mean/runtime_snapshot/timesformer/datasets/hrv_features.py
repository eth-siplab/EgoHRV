"""Read the repository's interleaved predicted HR/log-variance HRV input."""
from pathlib import Path

import numpy as np


def load_hrv_tokens(directory, take):
    if Path(take).name != take or take in {".", ".."}:
        raise ValueError(f"Invalid take name: {take}")
    path = Path(directory) / f"{take}_hrs.npy"
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1 or not len(values) or len(values) % 2 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite interleaved HR/logvar tokens: {path}, shape {values.shape}")
    return values.astype(np.float32)
