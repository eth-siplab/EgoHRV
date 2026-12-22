#!/usr/bin/env python3
"""Run PulseFormer fold 0 and export predicted PPG differences per window."""
import argparse
from pathlib import Path
import numpy as np
import torch
from egohrv_models.PulseFormer import PulseFormer
from inference import numeric_suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--participant', required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output .npz file')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error('batch size and max windows must be positive')
    if args.output.suffix != '.npz':
        parser.error('--output must end in .npz')
    paths = sorted(args.input_dir.glob(f'{args.participant}_input_et*.npy'), key=numeric_suffix)
    if args.max_windows is not None:
        paths = paths[:args.max_windows]
    if not paths:
        raise FileNotFoundError('No preprocessed eye clips found')
    package = Path(__file__).resolve().parent
    model = PulseFormer().to(args.device).eval()
    model.load_state_dict(torch.load(package/'weights/pulseformer_fold0_epoch27.pth',
                                    map_location=args.device, weights_only=True), strict=True)
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start:start+args.batch_size]
            eyes = np.stack([np.load(path, allow_pickle=False) for path in batch]).astype(np.float32)
            imu = np.stack([np.load(args.input_dir/f'{args.participant}_input_imu_right{numeric_suffix(path)}.npy',
                                    allow_pickle=False) for path in batch]).astype(np.float32)
            if eyes.shape[1:] != (1,128,48,128) or imu.shape[1:] != (128,):
                raise ValueError(f'Unexpected input shapes: {eyes.shape}, {imu.shape}')
            if not np.isfinite(eyes).all() or not np.isfinite(imu).all():
                raise ValueError('Nonfinite inputs')
            out = model(torch.from_numpy(eyes).to(args.device), torch.from_numpy(imu).to(args.device))
            if not torch.isfinite(out).all():
                raise ValueError('Nonfinite predictions')
            predictions.append(out.cpu().numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, predicted_ppg_differences=np.concatenate(predictions),
                        window_indices=np.array([numeric_suffix(path) for path in paths]),
                        participant=np.array(args.participant), fps=np.array(30.0))
    print(f'Wrote {len(paths)} predicted 128-sample windows to {args.output}')


if __name__ == '__main__':
    main()
