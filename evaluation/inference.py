#!/usr/bin/env python3
"""Run the released fold-0 EgoHRV models on preprocessed 128-frame clips."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch
from scipy import signal

from egohrv_models.PhysNetSA_hrv import PhysNetSA_hrv
from egohrv_models.UNet import UNET_1D_simp


def numeric_suffix(path: Path) -> int:
    match = re.search(r"(\d+)\.npy$", path.name)
    if match is None:
        raise ValueError(f"Cannot extract window index from {path.name}")
    return int(match.group(1))


def spectrum(x: torch.Tensor, n_fft: int = 255) -> torch.Tensor:
    """Match the Fourier-magnitude representation used during training."""
    window = torch.hann_window(x.shape[-1], periodic=True, dtype=x.dtype, device=x.device)
    magnitude = torch.abs(torch.fft.rfft(x * window.view(1, 1, -1), n=n_fft, dim=-1))
    return torch.log1p(magnitude)


def metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(prediction) & np.isfinite(reference) & (reference > 0)
    prediction = prediction[valid]
    reference = reference[valid]
    if prediction.size == 0:
        return {}
    error = prediction - reference
    correlation = float(np.corrcoef(prediction, reference)[0, 1]) if prediction.size > 1 else float("nan")
    return {
        "n": int(prediction.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": float(np.mean(np.abs(error / reference)) * 100.0),
        "pearson_r": correlation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--participant", required=True, help="Participant/file prefix, e.g. 001")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()

    package = Path(__file__).resolve().parent
    eye_files = sorted(args.input_dir.glob(f"{args.participant}_input_et*.npy"), key=numeric_suffix)
    if args.max_windows is not None:
        eye_files = eye_files[: args.max_windows]
    if not eye_files:
        raise FileNotFoundError(f"No {args.participant}_input_et*.npy files in {args.input_dir}")

    device = torch.device(args.device)
    visual = PhysNetSA_hrv(frames=128, in_channels=1).to(device).eval()
    visual.load_state_dict(
        torch.load(package / "weights" / f"egohrv_visual_fold{args.fold}_epoch{[52,72,69,54,62][args.fold]}.pth", map_location=device, weights_only=True),
        strict=True,
    )
    ibi_model = UNET_1D_simp(input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1).to(device).eval()
    ibi_model.load_state_dict(
        torch.load(package / "weights/cross_domain_ibi.pth", map_location=device, weights_only=True),
        strict=True,
    )

    predicted_differences = []
    with torch.inference_mode():
        for start in range(0, len(eye_files), args.batch_size):
            batch_files = eye_files[start : start + args.batch_size]
            batch = torch.from_numpy(np.stack([np.load(path) for path in batch_files])).float().to(device)
            predicted_differences.append(visual(batch).cpu().numpy())

    # Match the released evaluation pipeline: integrate, detrend, suppress the
    # local moving average, band-pass, and normalize each 128-sample window.
    waveform = np.concatenate(predicted_differences, axis=0).reshape(-1)
    waveform = signal.detrend(np.cumsum(waveform - waveform.mean()))
    kernel_length = max(3, int(30) | 1)
    moving_average = np.convolve(waveform, np.ones(kernel_length) / kernel_length, mode="same")
    waveform = waveform - moving_average
    sos = signal.butter(2, [0.5, 8.0], btype="bandpass", fs=30, output="sos")
    waveform = signal.sosfiltfilt(sos, waveform.astype(np.float64))
    windows = waveform.reshape(len(eye_files), 128)
    windows = (windows - windows.mean(axis=1, keepdims=True)) / (windows.std(axis=1, keepdims=True) + 1e-6)

    imu_windows = []
    references = []
    has_references = True
    for eye_path in eye_files:
        index = numeric_suffix(eye_path)
        imu_path = args.input_dir / f"{args.participant}_input_imu_right{index}.npy"
        if not imu_path.is_file():
            raise FileNotFoundError(imu_path)
        imu_windows.append(np.load(imu_path))
        label_path = args.input_dir / f"{args.participant}_label_ecg{index}.npy"
        if label_path.is_file():
            references.append(float(np.load(label_path)))
        else:
            has_references = False

    ppg = torch.from_numpy(windows.astype(np.float32)).unsqueeze(1).to(device)
    imu = torch.from_numpy(np.asarray(imu_windows, dtype=np.float32)).unsqueeze(1).to(device)
    with torch.inference_mode():
        mean_ibi_seconds, log_variance = ibi_model(spectrum(ppg), spectrum(imu))
    predicted_ibi_ms = mean_ibi_seconds.cpu().numpy() * 1000.0
    predicted_hr_bpm = 60000.0 / predicted_ibi_ms
    log_variance = log_variance.cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        header = ["window", "ibi_ms", "hr_bpm", "log_variance"]
        if has_references:
            header += ["reference_ibi_ms", "reference_hr_bpm"]
        writer.writerow(header)
        for row, (ibi, hr, logvar) in enumerate(zip(predicted_ibi_ms, predicted_hr_bpm, log_variance)):
            values = [row, float(ibi), float(hr), float(logvar)]
            if has_references:
                reference_ibi = references[row]
                values += [reference_ibi, 60000.0 / reference_ibi]
            writer.writerow(values)

    print(f"Wrote {len(predicted_ibi_ms)} windows to {args.output}")
    if has_references:
        reference_ibi = np.asarray(references, dtype=np.float32)
        reference_hr = 60000.0 / reference_ibi
        print("IBI:", metrics(predicted_ibi_ms, reference_ibi))
        print("HR:", metrics(predicted_hr_bpm, reference_hr))


if __name__ == "__main__":
    main()
