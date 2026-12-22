import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

def pan_tompkins_rpeaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """
    ecg: 1D numpy array
    fs: sampling rate (Hz)
    returns: indices of detected R-peaks (int array)
    """
    ecg = np.asarray(ecg, float)
    if ecg.ndim != 1 or ecg.size < int(0.6*fs):
        return np.array([], dtype=int)

    # 1) Bandpass (≈5–15 Hz; Pan-Tompkins uses ~5–15 Hz)
    nyq = 0.5 * fs
    lo, hi = 5.0/nyq, 15.0/nyq
    lo = max(lo, 1e-6)
    hi = min(hi, 0.99)
    sos = butter(3, [lo, hi], btype="bandpass", output="sos")
    bp = sosfiltfilt(sos, ecg - np.median(ecg))

    # 2) Derivative ([-1, -2, 0, 2, 1] * fs/8) — matches Pan-Tompkins
    dker = np.array([-1, -2, 0, 2, 1], dtype=float) * (fs / 8.0)
    der = np.convolve(bp, dker, mode="same")

    # 3) Squaring
    sq = der * der

    # 4) Moving-window integration (~150 ms)
    win = max(1, int(round(0.150 * fs)))
    box = np.ones(win, dtype=float) / win
    mwi = np.convolve(sq, box, mode="same")

    # 5) Peak detection on MWI with refractory + adaptive threshold
    # Refractory ~200 ms (can't have two QRS closer than this)
    distance = max(1, int(0.20 * fs))

    # Adaptive threshold: baseline = median; use a factor
    base = np.median(mwi)
    prom = 0.5 * np.std(mwi)  # simple, works well in practice
    height = base + 0.5 * (np.max(mwi) - base) * 0.2  # gentle floor

    cand_peaks, _ = find_peaks(mwi, distance=distance, prominence=prom, height=height)
    if cand_peaks.size == 0:
        return cand_peaks

    # 6) Back-search around each MWI peak to the true R on the bandpassed ECG
    # search window ±150 ms
    half = max(1, int(0.15 * fs))
    rpeaks = []
    N = bp.size
    for p in cand_peaks:
        L = max(0, p - half)
        R = min(N, p + half + 1)
        seg = bp[L:R]
        if seg.size == 0:
            continue
        r_local = np.argmax(seg)
        rpeaks.append(L + r_local)

    # Enforce refractory again on the refined peaks
    if len(rpeaks) == 0:
        return np.array([], dtype=int)
    rpeaks = np.array(sorted(rpeaks), dtype=int)
    keep = [0]
    for i in range(1, len(rpeaks)):
        if (rpeaks[i] - rpeaks[keep[-1]]) >= distance:
            keep.append(i)
    return rpeaks[keep]
