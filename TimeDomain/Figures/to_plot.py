# plot_rr_corr_seaborn.py
import os, glob
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager as fm

# ====== Font setup (Raleway) ======
# Put your Raleway *.ttf files in this folder
FONT_DIR = "/local/home/bdemirel/Projects/HRV_ego/TimeDomain/Figures/fonts"
TARGET_FAMILY = "Raleway"

def _load_raleway(font_dir: str, target_family: str) -> str:
    # register all TTFs in the folder
    if os.path.isdir(font_dir):
        for fp in glob.glob(os.path.join(font_dir, "*.ttf")):
            try:
                fm.fontManager.addfont(fp)
            except Exception:
                pass
    # try resolving the family (no fallback)
    try:
        _ = fm.findfont(fm.FontProperties(family=target_family), fallback_to_default=False)
        return target_family
    except Exception:
        return None

_loaded = _load_raleway(FONT_DIR, TARGET_FAMILY)
if _loaded:
    mpl.rcParams.update({
        "font.family": [_loaded],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    })
    print(f"[font] Using '{_loaded}' from {FONT_DIR}")
else:
    # hard fallback (shouldn't happen if your fonts are there)
    mpl.rcParams.update({
        "font.family": ["DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    })
    print("[font] Raleway not found; using DejaVu Sans")

# ====== IO ======
def _nan_filter(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]

def load_dataframe(results_dir: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "subject_*.npz"))):
        sid = int(os.path.splitext(os.path.basename(f))[0].split("_")[1])
        z = np.load(f, allow_pickle=True)
        rr_hat = z["rr_hat"].astype(float)
        rr_ecg = z["rr_ecg"].astype(float)
        mask   = z["mask"].astype(bool) if "mask" in z else np.ones_like(rr_hat, bool)
        hat = rr_hat[mask]; ecg = rr_ecg[mask]
        hat, ecg = _nan_filter(hat, ecg)
        if hat.size == 0: continue
        cov = float(z.get("coverage", np.nan)) if "coverage" in z else np.nan
        rows.append(pd.DataFrame({"subject": sid, "rr_ecg": ecg, "rr_hat": hat, "coverage": cov}))
    if not rows:
        return pd.DataFrame(columns=["subject","rr_ecg","rr_hat","coverage"])
    return pd.concat(rows, ignore_index=True)

# ====== Metrics ======
def metrics(y_hat: np.ndarray, y_true: np.ndarray):
    if y_hat.size == 0:
        return dict(MAE=np.nan, RMSE=np.nan, r=np.nan, Bias=np.nan)
    diff = y_hat - y_true
    return dict(
        MAE=float(np.mean(np.abs(diff))),
        RMSE=float(np.sqrt(np.mean(diff**2))),
        r=float(np.corrcoef(y_hat, y_true)[0,1]) if y_hat.size > 1 else np.nan,
        Bias=float(np.mean(diff)),
    )

def _ba_stats(y_hat: np.ndarray, y_true: np.ndarray):
    if y_hat.size == 0: return np.nan, np.nan, np.nan, np.nan
    diff = y_hat - y_true
    bias = float(np.mean(diff))
    sd   = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return bias, bias - 1.96*sd, bias + 1.96*sd, sd

# ====== Bland–Altman (per subject) ======
def _plot_ba_subject(y_hat, y_true, out_dir, sid,
                     dot_size=8, alpha=0.25, label_size=8, tick_size=9,
                     title_size=11, max_vector_points=2000):
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="ticks", context="talk")
    sns.set_context("talk", rc={"axes.titlesize": title_size})

    point_blue = sns.color_palette("deep")[0]
    accent_red = sns.color_palette("flare", n_colors=6)[3]

    y_hat = np.asarray(y_hat, float); y_true = np.asarray(y_true, float)
    y_hat, y_true = _nan_filter(y_hat, y_true)
    if y_hat.size == 0: return

    mean_vals = (y_hat + y_true)/2.0
    diff_vals = y_hat - y_true
    bias, lo, hi, _ = _ba_stats(y_hat, y_true)

    # small subsample for SVG weight only
    rng = np.random.default_rng(12345 + int(sid))
    if mean_vals.size > max_vector_points:
        idx = rng.choice(mean_vals.size, size=max_vector_points, replace=False)
        x_plot, y_plot = mean_vals[idx], diff_vals[idx]
    else:
        x_plot, y_plot = mean_vals, diff_vals

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.scatter(x_plot, y_plot, c=[point_blue], s=dot_size, alpha=alpha,
               edgecolors="none", linewidths=0, zorder=1)
    ax.axhline(bias, ls="-",  c=accent_red, lw=1.2, zorder=3)
    ax.axhline(lo,   ls="--", c=accent_red, lw=1.0, zorder=3)
    ax.axhline(hi,   ls="--", c=accent_red, lw=1.0, zorder=3)
    ax.set_xlabel("Mean RR (ms)", fontsize=label_size)
    ax.set_ylabel("RR difference (PPG − ECG) (ms)", fontsize=label_size)
    ax.tick_params(labelsize=tick_size, length=3, width=0.6)
    for s in ax.spines.values(): s.set_linewidth(0.6)
    fig.text(0.015, 0.985, f"bias={bias:.0f} ms\nLOA={lo:.0f}, {hi:.0f} ms",
             ha="left", va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"))
    sns.despine(ax=ax)
    fig.tight_layout()
    out_svg = os.path.join(out_dir, f"ba_subject_{int(sid)}.svg")
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_svg}")

# ====== Per-subject correlation ======
def plot_per_subject(df: pd.DataFrame, out_dir: str,
                     dot_size=8, alpha=0.25,
                     title_size=11, label_size=8, tick_size=9,
                     max_vector_points=2000):
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="ticks", context="talk")
    sns.set_context("talk", rc={"axes.titlesize": title_size})

    point_blue = sns.color_palette("deep")[0]
    flare_red  = sns.color_palette("flare", n_colors=6)[3]
    rng = np.random.default_rng(12345)

    def _maybe_subsample(x, y, k):
        n = len(x)
        if n <= k: return x, y
        idx = rng.choice(n, size=k, replace=False)
        return x[idx], y[idx]

    for sid, d in df.groupby("subject"):
        yh = d["rr_hat"].values
        yt = d["rr_ecg"].values
        yh, yt = _nan_filter(yh, yt)
        if yh.size == 0: continue

        m = metrics(yh, yt)
        x_svg, y_svg = _maybe_subsample(yt, yh, max_vector_points)
        mn = float(np.nanmin([np.min(yt), np.min(yh)]))
        mx = float(np.nanmax([np.max(yt), np.max(yh)]))

        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        ax.scatter(x_svg, y_svg, c=[point_blue], s=dot_size, alpha=alpha,
                   edgecolors="none", linewidths=0, zorder=1)
        ax.plot([mn, mx], [mn, mx], ls="--", c=flare_red, lw=1.2, zorder=3)
        ax.set_xlim(mn, mx); ax.set_ylim(mn, mx)
        ax.set_xlabel("ECG RR (ms)", fontsize=label_size)
        ax.set_ylabel("Estimated RR (ms)", fontsize=label_size)
        ax.tick_params(labelsize=tick_size, length=3, width=0.6)
        for s in ax.spines.values(): s.set_linewidth(0.6)
        fig.text(0.015, 0.985, f"r={m['r']:.2f}, MAE={m['MAE']:.0f} ms\nRMSE={m['RMSE']:.0f} ms",
                 ha="left", va="top", fontsize=8,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"))
        sns.despine(ax=ax)
        fig.tight_layout()
        out_svg = os.path.join(out_dir, f"corr_subject_{int(sid)}.svg")
        fig.savefig(out_svg, format="svg", bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_svg}")

        _plot_ba_subject(yh, yt, out_dir, int(sid),
                         dot_size=dot_size, alpha=alpha,
                         label_size=label_size, tick_size=tick_size,
                         title_size=title_size, max_vector_points=max_vector_points)

# ====== Main ======
def main(results_dir: str, out_dir: str = None, per_subject: bool = True):
    out_dir = out_dir or results_dir
    os.makedirs(out_dir, exist_ok=True)
    df = load_dataframe(results_dir)
    if df.empty:
        print("No valid data found. Check:", results_dir)
        return
    if per_subject:
        plot_per_subject(df, out_dir)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=str, required=True,
                    help="Folder with subject_*.npz from save_subject_results")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Folder to write plots (defaults to results_dir)")
    ap.add_argument("--no_per_subject", action="store_true",
                    help="Skip per-subject plots")
    args = ap.parse_args()
    main(args.results_dir, args.out_dir, per_subject=(not args.no_per_subject))

