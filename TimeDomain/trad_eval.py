# hrv_eval_rr_only.py
from functools import lru_cache
from typing import Iterator, Tuple, Dict, List, Optional, Set
from utils import _hrv_windowed, _hrv_freq_windowed, _compute_ba_pct, save_subject_results, print_aggregate
from utils import _ibi_pair_metrics, _hrv_basic
import numpy as np
from scipy.signal import butter, find_peaks, welch, sosfiltfilt
import os, multiprocessing as mp, argparse
import matplotlib.pyplot as plt
from itertools import count
from Pan_Tompkins import pan_tompkins_rpeaks

# ---------- Config ----------
BASE_DIR = "/local/data/shared/egoPPG"
SUBJECT_DIRS = sorted(d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d)))
assert len(SUBJECT_DIRS) >= 1, f"No subject folders found in {BASE_DIR}"

# global window counter so filenames are unique across calls
_ECG_DBG_ID = 0
# separate Fs
FS_ECG = 1024
FS_PPG = 30

ECG_IBI_MIN_MS, ECG_IBI_MAX_MS = 300.0, 2000.0
WIN_SEC = 4.0
STEP_SEC = 4.0

# PPG processing / foot detection
BP_LO, BP_HI = 0.5, 8.0
PEAK_MAX_BPM = 220
FOOT_SEARCH_BACK_MS = 350.0
FOOT_MIN_IBI_MS, FOOT_MAX_IBI_MS = 300.0, 2000.0
PPG_QC_MIN_BEATS = 3
PPG_OUTLIER_PCT = 0.50

# QC knobs
HR_MIN_BPM, HR_MAX_BPM = 30.0, 200.0
CV_MAX = 0.35
SNR_DB_MIN = 15.0
KEEP_TOP_FRAC = 1.00
SNR_FLOOR_DB = 0.0

_SNR_WELCH = dict(nperseg=256, noverlap=128, window="hann", detrend="constant", scaling="density")
_SNR_BANDS = dict(sig=(0.7, 3.0), noise_lo=(0.15, 0.5), noise_hi=(3.0, 8.0))

# ---------- IO ----------
def subject_path(idx: int) -> str:
    return os.path.join(BASE_DIR, SUBJECT_DIRS[int(idx)])

@lru_cache(None)
def load_subject(idx: int) -> Dict[str, np.ndarray]:
    sp = subject_path(idx)
    sid = os.path.basename(sp)
    ecg_fp = os.path.join(sp, f"{sid}_ecg_original_fps.npy")
    # ppg_fp = os.path.join(sp, f"{sid}_ppg_nose_original_fps.npy")
    ppg_fp = os.path.join(sp, f"{sid}_ppg_nose.npy")
    assert os.path.exists(ecg_fp), f"Missing {ecg_fp}"
    assert os.path.exists(ppg_fp), f"Missing {ppg_fp}"
    return {"ecg": np.load(ecg_fp).astype(float, copy=False),
            "ppg": np.load(ppg_fp).astype(float, copy=False)}

# ---------- Helpers ----------
def _iter_fixed_windows(x: np.ndarray, fs: float, win_sec: float, step_sec: float):
    L = int(win_sec * fs); H = int(step_sec * fs)
    if L <= 0 or H <= 0 or x.size < L: return
    for start in range(0, x.size - L + 1, H):
        yield x[start:start + L]

@lru_cache(None)
def _bp_sos(lo: float, hi: float, fs: float, order: int = 2):
    nyq = 0.5 * fs
    return butter(order, [lo/nyq, hi/nyq], btype="band", output="sos")

def _ppg_preprocess(ppg: np.ndarray, fs: float = None) -> np.ndarray:
    if fs is None: fs = FS_PPG
    sos = _bp_sos(BP_LO, BP_HI, fs, order=2)
    x = ppg - np.median(ppg)
    return sosfiltfilt(sos, x)

def _ecg_preprocess(ecg: np.ndarray, fs: float = None) -> np.ndarray:
    if fs is None: fs = FS_ECG
    sos = _bp_sos(5.0, 15.0, fs, order=2)
    x = ecg - np.median(ecg)
    return sosfiltfilt(sos, x)

def _min_peak_dist(fs: float) -> int:
    return max(1, int(fs * (60.0 / PEAK_MAX_BPM)))

def _single_ibi_ms_from_ecg(ecg_win: np.ndarray, fs: float) -> Optional[float]:
    global _ECG_DBG_ID
    rpeaks = pan_tompkins_rpeaks(ecg_win, fs)

    # --- plot & save --- > only debugging
    # if _ECG_DBG_ID < 10:
    #     out_dir = "ecg_debug"
    #     os.makedirs(out_dir, exist_ok=True)
    #     t = np.arange(ecg_win.size) / fs

    #     plt.figure(figsize=(8, 2.2))
    #     plt.plot(t, ecg_win, lw=1.0)
    #     if rpeaks.size:
    #         plt.scatter(t[rpeaks], ecg_win[rpeaks], s=20, marker="o")
    #     plt.xlabel("Time (s)")
    #     plt.ylabel("ECG (a.u.)")
    #     plt.title(f"ecg_win #{_ECG_DBG_ID:06d} | fs={fs:g} Hz | peaks={rpeaks.size}")
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(out_dir, f"ecg_win_{_ECG_DBG_ID:06d}.pdf"), format="pdf", bbox_inches="tight")
    #     plt.close()
    #     _ECG_DBG_ID += 1
    # --- end plot ---

    if rpeaks.size < 2:
        return None
    rr = (np.diff(rpeaks) / fs) * 1000.0
    rr = rr[(rr >= ECG_IBI_MIN_MS) & (rr <= ECG_IBI_MAX_MS) & np.isfinite(rr)]
    if rr.size == 0:
        return None
    m = float(np.mean(rr))
    hr = 60000.0 / m
    if not (HR_MIN_BPM <= hr <= HR_MAX_BPM):
        return None
    return m

def _foot_points_from_peaks(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    min_dist = _min_peak_dist(fs)
    prom = max(np.std(x) * 0.1, 0.02 * (np.max(x) - np.min(x)))
    peaks, _ = find_peaks(x, distance=min_dist, prominence=prom)
    if peaks.size == 0: return np.array([], int), np.array([], int)
    max_back = int((FOOT_SEARCH_BACK_MS/1000.0) * fs)
    feet, kept = [], []
    for pk in peaks:
        left = max(0, pk - max_back)
        if left >= pk: continue
        seg = x[left:pk]
        if seg.size == 0: continue
        foot_idx = left + int(np.argmin(seg))
        feet.append(foot_idx); kept.append(pk)
    if not feet: return np.array([], int), np.array([], int)
    feet = np.array(feet, int); kept = np.array(kept, int)
    order = np.argsort(feet); feet = feet[order]; kept = kept[order]
    min_sep = int(fs * 0.1)
    keep = [0]
    for i in range(1, len(feet)):
        if feet[i] - feet[keep[-1]] >= min_sep:
            keep.append(i)
    return feet[keep], kept[keep]

def _ppg_rr_from_preprocessed(xf: np.ndarray, fs: float = None) -> Optional[np.ndarray]:
    if fs is None: fs = FS_PPG
    feet, _ = _foot_points_from_peaks(xf, fs)
    if feet.size < 2: return None
    rr = (np.diff(feet) / fs) * 1000.0
    rr = rr[(rr >= FOOT_MIN_IBI_MS) & (rr <= FOOT_MAX_IBI_MS) & np.isfinite(rr)]
    if rr.size == 0: return None
    med = np.median(rr); lo = (1.0 - PPG_OUTLIER_PCT) * med; hi = (1.0 + PPG_OUTLIER_PCT) * med
    rr = rr[(rr >= lo) & (rr <= hi)]
    if rr.size < PPG_QC_MIN_BEATS: return None
    mean_rr = float(np.mean(rr)); hr_bpm = 60000.0 / mean_rr
    if not (HR_MIN_BPM <= hr_bpm <= HR_MAX_BPM): return None
    cv = float(np.std(rr, ddof=1) / mean_rr) if rr.size > 1 else np.inf
    if cv > CV_MAX: return None
    return rr.astype(float, copy=False)

def _ppg_is_valid(ppg_win: np.ndarray) -> bool:
    return np.isfinite(ppg_win).all()

def _clean_ibi_entry(x) -> Optional[np.ndarray]:
    if x is None: return None
    a = np.asarray(x, float).ravel()
    a = a[np.isfinite(a)]
    return a if a.size else None

# ---------- Windows (time-aligned by duration) ----------
def iter_windows(idx: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Yields (ppg_window, ecg_ibi_ms_array_of_len_1) with 4s windows.
    Uses FS_PPG for PPG and FS_ECG for ECG.
    """
    d = load_subject(idx); ecg = d["ecg"]; ppg = d["ppg"]
    for ppg_win, ecg_win in zip(
        _iter_fixed_windows(ppg, FS_PPG, WIN_SEC, STEP_SEC),
        _iter_fixed_windows(ecg, FS_ECG, WIN_SEC, STEP_SEC),
    ):
        if not _ppg_is_valid(ppg_win): continue
        ibi = _single_ibi_ms_from_ecg(ecg_win, FS_ECG)
        if ibi is None: continue
        yield ppg_win.astype(float, copy=False), np.array([ibi], float)

# ---------- Per-subject ----------
def eval_subject_rr_only(idx: int) -> Dict[str, object]:
    xfs, ecgs = [], []

    for ppg_win, ecg_ibi in iter_windows(idx):
        xf = _ppg_preprocess(ppg_win, FS_PPG)
        xfs.append(xf)
        ecgs.append(ecg_ibi)

    n_all = len(xfs)
    if n_all == 0:
        return {
            "subject": idx,
            "rr_hat_np": np.array([], float),
            "rr_ecg_np": np.array([], float),
            "final_keep": np.array([], bool),
            "coverage": 0.0,
            "kept_frac": 0.0,
        }

    # keep everything
    keep_mask = np.ones(n_all, dtype=bool)

    def _mean_ecg_ibi_ms(v):
        v = np.asarray(v, float)
        v = v[(v >= ECG_IBI_MIN_MS) & (v <= ECG_IBI_MAX_MS) & np.isfinite(v)]
        return float(np.mean(v)) if v.size else None

    mean_ppg_list, mean_ecg_list = [], []
    for i in range(n_all):
        m_ecg = _mean_ecg_ibi_ms(ecgs[i])
        if m_ecg is None:
            continue
        rr_p = _ppg_rr_from_preprocessed(xfs[i], FS_PPG)
        if rr_p is None:
            continue
        mean_ppg_list.append(float(np.mean(rr_p)))
        mean_ecg_list.append(float(m_ecg))

    if len(mean_ppg_list) == 0:
        return {
            "subject": idx,
            "rr_hat_np": np.array([], float),
            "rr_ecg_np": np.array([], float),
            "final_keep": np.array([], bool),
            "coverage": 0.0,
            "kept_frac": float(np.mean(keep_mask)),
        }

    rr_hat_np = np.array(mean_ppg_list, float)
    rr_ecg_np = np.array(mean_ecg_list, float)
    final_keep = np.isfinite(rr_hat_np) & np.isfinite(rr_ecg_np)

    return {
        "subject": idx,
        "rr_hat_np": rr_hat_np,
        "rr_ecg_np": rr_ecg_np,
        "final_keep": final_keep.astype(bool, copy=False),
        "coverage": 100.0,          # always 100%
        "kept_frac": 1.0,           # kept all windows
    }

# --- Exclusions + CLI ---
EXCLUDE_SUBJECTS: Set[int] = set()
parser = argparse.ArgumentParser(description='argument settings')
parser.add_argument("--out_dir", required=True)
parser.add_argument("--exclude", type=str, default="")
parser.add_argument("--workers", type=int, default=os.cpu_count())
parser.add_argument("--subjects", type=str, default=None)
parser.add_argument("--debug-subject", type=int, default=None)
parser.add_argument("--fs_ecg", type=float, default=1024, help="ECG sampling rate (Hz)")
parser.add_argument("--fs_ppg", type=float, default=128.0, help="PPG sampling rate (Hz)")

# ---------- Run ----------
if __name__ == "__main__":
    args = parser.parse_args()
    # update globals for Fs
    FS_ECG = float(args.fs_ecg)
    FS_PPG = float(args.fs_ppg)

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    if args.exclude:
        try:
            EXCLUDE_SUBJECTS |= {int(x) for x in args.exclude.split(",") if x.strip() != ""}
        except ValueError:
            print(f"[warn] Could not parse --exclude list: {args.exclude!r}")
    print(f"[info] Excluding from aggregates: {sorted(EXCLUDE_SUBJECTS)}")
    print(f"[info] FS_ECG={FS_ECG} Hz | FS_PPG={FS_PPG} Hz")

    all_ids = list(range(len(SUBJECT_DIRS)))
    subj_ids = all_ids if not args.subjects else [i for i in all_ids if i in {int(s) for s in args.subjects.split(",") if s.strip()}]

    if args.debug_subject is not None:
        per_subj = [eval_subject_rr_only(args.debug_subject)]
    else:
        if (args.workers or 0) <= 1:
            per_subj = [eval_subject_rr_only(i) for i in subj_ids]
        else:
            with mp.Pool(processes=args.workers) as pool:
                per_subj = pool.map(eval_subject_rr_only, subj_ids)

    # accumulate + print/save (unchanged from your script) ...
    subj_results = {}
    for r in per_subj:
        sid        = int(r["subject"])
        rr_hat_np  = r["rr_hat_np"]
        rr_ecg_np  = r["rr_ecg_np"]
        final_keep = r["final_keep"].astype(bool)
        coverage   = float(r["coverage"])
        kept_frac  = float(r["kept_frac"])
        nh, ne, nk = rr_hat_np.size, rr_ecg_np.size, int(final_keep.sum())
        print(f"[Subj {sid:02d}] rr_hat={nh}, rr_ecg={ne}, kept={nk} | coverage={coverage:.1f}% | kept_frac={kept_frac*100:.1f}%")

        metrics = {"MAE": np.nan, "RMSE": np.nan, "Bias": np.nan, "r": np.nan}
        hrv_hat = {"SDNN": np.nan, "RMSSD": np.nan}
        hrv_ecg = {"SDNN": np.nan, "RMSSD": np.nan}
        hrv_win_hat = {k: np.nan for k in ["SDNN5m_mean","RMSSD5m_mean","Nwin5m","SDNN10m_mean","RMSSD10m_mean","Nwin10m"]}
        hrv_win_ecg = {k: np.nan for k in ["SDNN5m_mean","RMSSD5m_mean","Nwin5m","SDNN10m_mean","RMSSD10m_mean","Nwin10m"]}
        freq_win_hat = {"LF5m_vals": np.array([]), "HF5m_vals": np.array([]), "LF10m_vals": np.array([]), "HF10m_vals": np.array([])}
        freq_win_ecg = {"LF5m_vals": np.array([]), "HF5m_vals": np.array([]), "LF10m_vals": np.array([]), "HF10m_vals": np.array([])}
        LF5_bias_pct=HF5_bias_pct=LF10_bias_pct=HF10_bias_pct=np.nan
        LF5_loa_lo_pct=HF5_loa_lo_pct=LF10_loa_lo_pct=HF10_loa_lo_pct=np.nan
        LF5_loa_hi_pct=HF5_loa_hi_pct=LF10_loa_hi_pct=HF10_loa_hi_pct=np.nan
        LF5_n=HF5_n=LF10_n=HF10_n=0

        if np.any(final_keep):
            metrics = _ibi_pair_metrics(rr_hat_np[final_keep], rr_ecg_np[final_keep], np.ones(final_keep.sum(), bool))
            hrv_hat = _hrv_basic(rr_hat_np[final_keep])
            hrv_ecg = _hrv_basic(rr_ecg_np[final_keep])
            hrv_win_hat = _hrv_windowed(rr_hat_np, final_keep, step_sec=2, win_minutes=(5, 10))
            hrv_win_ecg = _hrv_windowed(rr_ecg_np, final_keep, step_sec=2, win_minutes=(5, 10))
            freq_win_hat = _hrv_freq_windowed(rr_hat_np, final_keep, step_sec=2, win_minutes=(5, 10), fs_resample=4.0, use_log10=True)
            freq_win_ecg = _hrv_freq_windowed(rr_ecg_np, final_keep, step_sec=2, win_minutes=(5, 10), fs_resample=4.0, use_log10=True)

            (LF5_bias_pct, LF5_loa_lo_pct, LF5_loa_hi_pct, LF5_n,
             LF5_med_pct, LF5_q25_pct, LF5_q75_pct) = _compute_ba_pct(
                freq_win_hat["LF5m_vals"], freq_win_ecg["LF5m_vals"],
                freq_win_hat["LF5m_idx"],  freq_win_ecg["LF5m_idx"])
            (HF5_bias_pct, HF5_loa_lo_pct, HF5_loa_hi_pct, HF5_n,
             HF5_med_pct, HF5_q25_pct, HF5_q75_pct) = _compute_ba_pct(
                freq_win_hat["HF5m_vals"], freq_win_ecg["HF5m_vals"],
                freq_win_hat["HF5m_idx"],  freq_win_ecg["HF5m_idx"])
            (LF10_bias_pct, LF10_loa_lo_pct, LF10_loa_hi_pct, LF10_n,
             LF10_med_pct, LF10_q25_pct, LF10_q75_pct) = _compute_ba_pct(
                freq_win_hat["LF10m_vals"], freq_win_ecg["LF10m_vals"],
                freq_win_hat["LF10m_idx"], freq_win_ecg["LF10m_idx"])
            (HF10_bias_pct, HF10_loa_lo_pct, HF10_loa_hi_pct, HF10_n,
             HF10_med_pct, HF10_q25_pct, HF10_q75_pct) = _compute_ba_pct(
                freq_win_hat["HF10m_vals"], freq_win_ecg["HF10m_vals"],
                freq_win_hat["HF10m_idx"], freq_win_ecg["HF10m_idx"])

        subj_results[sid] = {
            "rr_hat": rr_hat_np, "rr_ecg": rr_ecg_np, "mask": final_keep.astype(np.uint8),
            "metrics": metrics, "hrv_hat": hrv_hat, "hrv_ecg": hrv_ecg,
            "hrv_win_hat": hrv_win_hat, "hrv_win_ecg": hrv_win_ecg,
            "freq_win_hat": freq_win_hat, "freq_win_ecg": freq_win_ecg,
            "freq_ba": {
                "LF5_bias_pct": LF5_bias_pct, "LF5_loa_lo_pct": LF5_loa_lo_pct, "LF5_loa_hi_pct": LF5_loa_hi_pct, "LF5_n": LF5_n,
                "HF5_bias_pct": HF5_bias_pct, "HF5_loa_lo_pct": HF5_loa_lo_pct, "HF5_loa_hi_pct": HF5_loa_hi_pct, "HF5_n": HF5_n,
                "LF10_bias_pct": LF10_bias_pct, "LF10_loa_lo_pct": LF10_loa_lo_pct, "LF10_loa_hi_pct": LF10_loa_hi_pct, "LF10_n": LF10_n,
                "HF10_bias_pct": HF10_bias_pct, "HF10_loa_lo_pct": HF10_loa_lo_pct, "HF10_loa_hi_pct": HF10_loa_hi_pct, "HF10_n": HF10_n,
                "LF5_med_pct": LF5_med_pct, "LF5_q25_pct": LF5_q25_pct, "LF5_q75_pct": LF5_q75_pct,
                "HF5_med_pct": HF5_med_pct, "HF5_q25_pct": HF5_q25_pct, "HF5_q75_pct": HF5_q75_pct,
                "LF10_med_pct": LF10_med_pct, "LF10_q25_pct": LF10_q25_pct, "LF10_q75_pct": LF10_q75_pct,
                "HF10_med_pct": HF10_med_pct, "HF10_q25_pct": HF10_q25_pct, "HF10_q75_pct": HF10_q75_pct,
            },
            "coverage": coverage, "q_tau": kept_frac,
        }

    csv_path = save_subject_results(subj_results, out_dir, fold_tag="rr_only")
    print(f"Subject-wise results saved to: {out_dir}")
    print(f"Summary CSV: {csv_path}")
    print("\n=== Aggregate metrics (across subjects) ===")
    print_aggregate(subj_results, exclude=EXCLUDE_SUBJECTS)

