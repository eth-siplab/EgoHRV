"""Validated take-level EyeBP features, with no media/model dependencies."""
from pathlib import Path

import numpy as np


FEATURE_DIMS = {"bp": 6, "joint": 192, "full": 294, "bp_hr": 15}
WINDOW_KEYS = {
    "bp": "surrogate_conditioned_delta_bp",
    "joint": "joint_features",
    "full": "features",
}


def take_name(video_path):
    parts = Path(video_path).parts
    if "takes" not in parts:
        raise ValueError(f"Expected an EgoExo4D takes/TAKE path: {video_path}")
    return parts[parts.index("takes") + 1]


def pool_windows(values):
    """Concatenate mean and population std over complete windows in a take."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("EyeBP windows must be a nonempty, finite N x D matrix")
    return np.concatenate((values.mean(0), values.std(0))).astype(np.float32)


def hr_style_bp_summary(values):
    """HR's five statistics per BP channel, ordered SBP, DBP, MAP."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite nonempty BP tokens shaped N x 3")
    difference = np.diff(values, axis=0).mean(0) if len(values) > 1 else np.zeros(3)
    return np.stack((values.mean(0), values.std(0), values.min(0), values.max(0), difference), axis=1).reshape(-1).astype(np.float32)


def load_take_features(directory, name, bank="bp", model=1):
    if bank not in FEATURE_DIMS:
        raise ValueError(f"Unknown EyeBP bank: {bank}")
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"Invalid take name: {name}")
    path = Path(directory) / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        if bool(data["calibrated"].item()):
            raise ValueError(f"Expected explicitly surrogate-conditioned cache: {path}")
        if int(data["model_id"].item()) != model:
            raise ValueError(f"Wrong EyeBP model in {path}; expected {model}")
        if str(data["take_name"].item()) != name:
            raise ValueError(f"Take ID mismatch: {path}")
        vector = np.asarray(data[f"pooled_{bank}"], dtype=np.float32)
    if vector.shape != (FEATURE_DIMS[bank],) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid {bank} feature vector in {path}: {vector.shape}")
    return vector
