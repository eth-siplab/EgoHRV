#!/usr/bin/env python3
"""Reproduce legacy eye/IMU inputs from synchronized egoPPG-DB NumPy files."""
import argparse
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parent


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HELPER = source_module('legacy_helper', PACKAGE/'original_sources/egoPPG/preprocessing/preprocessing_helper.py')


def prepare_task(frames, imu):
    """Preserve legacy task-wide normalization and its exact padding behavior."""
    resized = np.asarray([cv2.resize(frame, (128, 48), interpolation=cv2.INTER_AREA)
                          for frame in frames], dtype=np.float32)[..., None]
    eye = HELPER.diff_standardize_video(resized)
    transformed = np.asarray(imu, dtype=np.float64).copy()
    for channel in range(transformed.shape[1]):
        transformed[:, channel] = HELPER.diff_standardize_label(transformed[:, channel])
    magnitude = np.sqrt(np.sum(np.square(transformed[:, :3]), axis=1))
    count = len(eye)//128
    return (eye[:count*128].reshape(count, 128, 48, 128, 1).transpose(0, 4, 1, 2, 3),
            magnitude[:count*128].reshape(count, 128))


def ecg_labels(ecg, count):
    import neurokit2 as nk
    detector = source_module('legacy_peaks', PACKAGE/'original_sources/TimeDomain/Pan_Tompkins.py')
    clean = nk.ecg_clean(np.asarray(ecg), sampling_rate=1024, method='neurokit')
    window = int(round(128/30*1024))
    labels = np.full(count, np.nan)
    for index in range(count):
        peaks = detector.pan_tompkins_rpeaks(clean[index*window:(index+1)*window], 1024)
        intervals = np.diff(peaks)/1024*1000
        intervals = intervals[(intervals > 250) & (intervals < 2500)]
        if len(intervals):
            labels[index] = intervals.mean()
    for index in range(1, count):
        if not np.isfinite(labels[index]):
            labels[index] = labels[index-1]
    for index in range(count-2, -1, -1):
        if not np.isfinite(labels[index]):
            labels[index] = labels[index+1]
    if not np.isfinite(labels).all():
        raise ValueError('No valid ECG IBI in task; refusing to fabricate reference labels')
    return np.clip(labels, 250, 2500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--participants', nargs='+', required=True, help='001 002 ... or all')
    parser.add_argument('--config', type=Path, default=PACKAGE/'original_sources/egoPPG/configs/preprocessing/config_preprocessing_egohrv.yml')
    parser.add_argument('--tasks', nargs='+', help='Optional exact task keys, e.g. video office walking_1')
    parser.add_argument('--max-windows', type=int, help='Limit saved windows per participant for a smoke run')
    parser.add_argument('--with-ecg-labels', action='store_true', help='Optional scalar mean-IBI labels; requires NeuroKit2')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        parser.error('--max-windows must be positive')
    config = yaml.safe_load(args.config.read_text())
    assert (config['h'], config['w'], config['clip_length'], config['downsampling'], config['upsampling']) == (48, 128, 128, 1, 1)
    assert config['video_types'] == ['DiffStandardized'] and config['label_type'] == 'DiffStandardized'
    participants = list(config['task_times']) if args.participants == ['all'] else args.participants
    if args.tasks:
        known = {key for tasks in config['task_times'].values() for key in tasks}
        if set(args.tasks)-known:
            parser.error(f'Unknown task keys: {set(args.tasks)-known}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for subject in participants:
        timings = config['task_times'][subject]
        origin = timings['video'][0]
        folder = args.raw_root/subject
        frames = np.load(folder/f'{subject}_et.npy', mmap_mode='r', allow_pickle=False)
        imu = np.load(folder/f'{subject}_imu_right.npy', mmap_mode='r', allow_pickle=False)
        if frames.shape[1:] != (240, 640) or imu.ndim != 2 or imu.shape[1] < 3 or len(frames) != len(imu):
            raise ValueError(f'{subject}: expected synchronized (N,240,640) eyes and (N,>=3) IMU')
        ecg = np.load(folder/f'{subject}_ecg_original_fps.npy', mmap_mode='r') if args.with_ecg_labels else None
        rows, chunk, saved = [], 0, 0
        manifest = args.output_dir/f'{subject}_preprocessing_manifest.csv'
        if manifest.exists() and not args.overwrite:
            raise FileExistsError(f'{manifest}; use a new output directory or --overwrite')
        for task, (absolute_start, absolute_end) in timings.items():
            start, end = absolute_start-origin, absolute_end-origin
            count = (end-start)//128
            if args.tasks and task not in args.tasks:
                chunk += count
                continue
            if end > len(frames) or start < 0:
                raise ValueError(f'{subject}/{task}: activity interval exceeds source recording')
            eye, motion = prepare_task(frames[start:end], imu[start:end])
            labels = ecg_labels(ecg[round(start*1024/30):round(end*1024/30)], count) if ecg is not None else None
            limit = count if args.max_windows is None else min(count, args.max_windows-saved)
            for index in range(limit):
                items = [(f'{subject}_input_et{chunk+index}.npy', eye[index]),
                         (f'{subject}_input_imu_right{chunk+index}.npy', motion[index])]
                if labels is not None:
                    items.append((f'{subject}_label_ecg{chunk+index}.npy', labels[index]))
                for name, value in items:
                    destination = args.output_dir/name
                    if destination.exists() and not args.overwrite:
                        raise FileExistsError(destination)
                    if not np.isfinite(value).all():
                        raise ValueError(f'Nonfinite preprocessed input: {name}')
                    np.save(destination, value)
                activity = 'walking' if task.startswith('walking_') else task
                rows.append(dict(window=chunk+index, task=task, start_frame=start+128*index,
                                 end_frame_exclusive=start+128*(index+1),
                                 excluded_by_original_protocol=subject in config['exclusion_list'].get(activity, [])))
            saved += limit
            chunk += count
            print(f'{subject}/{task}: saved {limit} windows', flush=True)
            if args.max_windows is not None and saved >= args.max_windows:
                break
        if not rows:
            raise ValueError(f'{subject}: no selected windows')
        with manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
