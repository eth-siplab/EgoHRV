import os
import numpy as np

def load_egoPPG(base="/local/data/shared/egoPPG"):
    """
    Loads ECG/PPG for each subject folder under `base`.
    Expects files: <subject>_ecg_original_fps.npy and <subject>_ppg_nose_original_fps.npy
    Returns: {subject: {"ecg": np.ndarray, "ppg": np.ndarray}}
    """
    data = {}
    for s in sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))):
        ecg_path = os.path.join(base, s, f"{s}_ecg_original_fps.npy")
        ppg_path = os.path.join(base, s, f"{s}_ppg_nose_original_fps.npy")
        if os.path.exists(ecg_path) and os.path.exists(ppg_path):
            data[s] = {
                "ecg": np.load(ecg_path, allow_pickle=False),
                "ppg": np.load(ppg_path, allow_pickle=False),
            }
            print(f"{s}: ECG {data[s]['ecg'].shape}, PPG {data[s]['ppg'].shape}")
        else:
            print(f"Skipping {s}: missing files")
    print(f"Loaded {len(data)} subjects.")
    return data
