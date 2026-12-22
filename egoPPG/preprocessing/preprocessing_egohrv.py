import cv2
import glob
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import os
import pandas as pd
import yaml

from preprocessing.preprocessing_helper import chunk_data, save_chunks
from preprocessing.preprocessing_helper import diff_standardize_extended_video, diff_standardize_video, diff_video
from preprocessing.preprocessing_helper import diff_standardize_label, diff_label, standardize_label, standardize_video
from utils import get_adjusted_task_times, resample_signal, upsample_video, calculate_peaks

from functools import partial
from multiprocessing import Pool

import sys, pathlib
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]  # up from preprocessing to root
sys.path.append(str(PROJECT_ROOT))

from TimeDomain.Pan_Tompkins import pan_tompkins_rpeaks

def preprocess_videos(configs, participant, save_path):
    # Load frames
    frames = np.load(configs['original_data_path'] + f'/{participant}/{participant}_et.npy')
    frames = [cv2.resize(frames[i], (configs['w'], configs['h']), interpolation=cv2.INTER_AREA) for i in
              range(len(frames))]
    # N_chunks = len(frames) // configs['clip_length']
    frames = np.expand_dims(np.asarray(frames), axis=3)
    # frames = frames[:N_chunks * configs['clip_length'], :, :, :]  # remove first frames until first full chunk
    # import pdb; pdb.set_trace()
    task_times = get_adjusted_task_times(configs['task_times'][participant])
    chunk_idx = 0
    for task in task_times.keys():
        frames_task = frames[task_times[task][0]:task_times[task][1]]
        frames_task = frames_task[0::configs['downsampling']]  # downsample frames if specified

        # Interpolate between frames if upsampling is used
        if configs['upsampling'] > 1:
            frames_task = upsample_video(frames_task, configs['upsampling'], 'linear')

        # Normalize/standardize frames
        frames_processed = list()
        for video_type in configs['video_types']:
            f_c = frames_task.copy()
            if video_type == "Raw":
                frames_processed.append(np.asarray(f_c[:, :, :, :], dtype=np.float32))
            elif video_type == "Diff":
                frames_processed.append(diff_video(np.asarray(f_c, dtype=np.float32)))
            elif video_type == "DiffStandardized":
                frames_processed.append(diff_standardize_video(np.asarray(f_c, dtype=np.float32)))
            elif video_type == "DiffStandardizedExtended":
                frames_processed.append(diff_standardize_extended_video(np.asarray(f_c, dtype=np.float32)))
            elif video_type == "Standardized":
                frames_processed.append(standardize_video(np.asarray(f_c, dtype=np.float32)))
            else:
                os.rmdir(save_path)
                raise ValueError("Unsupported data type!")
        frames_processed = np.concatenate(frames_processed, axis=3)

        # Show first preprocessed image for validation
        if task == 'video':
            fig, ax = plt.subplots()
            ax.imshow(frames_processed[0, :, :, :1])
            ax.set_title(f'Participant {participant}')
            fig.show()
            if frames_processed.shape[3] > 1:
                fig, ax = plt.subplots()
                ax.imshow(frames_processed[0, :, :, 1:])
                fig.show()

        # Chunk and save frames
        frame_chunks = chunk_data(frames_processed, configs['clip_length'])
        frame_chunks = np.transpose(frame_chunks, (0, 4, 1, 2, 3))   # save as (N, C, D, W, H) for PyTorch
        save_chunks(frame_chunks, save_path + f'/{participant}_input_et', chunk_idx)
        chunk_idx += len(frame_chunks)


def preprocess_timeseries(configs, participant, save_path):
    task_times = get_adjusted_task_times(configs['task_times'][participant])

    # Expect sampling rates in configs['fs_all']: 'et' for PPG, 'ecg' for ECG
    fs_ppg = configs['fs_all'].get('et', None)
    fs_ecg = configs['fs_all'].get('ms_ecg', fs_ppg)  # fallback if ecg not provided

    for signal in ['ppg_nose', 'imu_right', 'ecg']:
        if signal == 'ecg':
            data_all = np.load(configs['original_data_path'] + f'/{participant}/{participant}_ecg_original_fps.npy')
        else:
            data_all = np.load(configs['original_data_path'] + f'/{participant}/{participant}_{signal}.npy')
        chunk_idx = 0

        for task in task_times.keys():
            if signal == 'ecg':
                # convert frame indices (30 Hz) -> ECG samples (1024 Hz)
                start_f, end_f = task_times[task]
                start = int(round(start_f * fs_ecg / fs_ppg))
                end   = int(round(end_f   * fs_ecg / fs_ppg))
                data = data_all[start:end]
            else:
                data = data_all[task_times[task][0]:task_times[task][1]]

            # --- Cleaning (signal-specific) ---
            if signal == 'ppg_nose':
                if fs_ppg is None:
                    raise ValueError("Missing sampling rate for PPG in configs['fs_all']['et']")
                data = nk.ppg_clean(data, sampling_rate=fs_ppg, method='elgendi')

            if signal == 'ecg':
                if fs_ecg is None:
                    raise ValueError("Missing sampling rate for ECG in configs['fs_all']['ecg']")
                # Robust ECG clean
                data = nk.ecg_clean(data, sampling_rate=fs_ecg, method='neurokit')

            # --- Down/Up sampling (same policy as others) ---
            data = data[0::configs['downsampling']]
            if configs['upsampling'] > 1:
                # resample to target length like PPG path
                target_len = data.shape[0] * configs['upsampling'] - 2
                data = resample_signal(data, target_len, 'linear')

            # --- Keep a copy before label transforms (needed for peaks/HRV) ---
            data_orig = data.copy()

            # --- Ensure 2D shape for label transforms ---
            if len(data.shape) == 1:
                data = np.expand_dims(data, axis=1)

            # --- Label transforms ---
            for i in range(data.shape[1]):
                if configs["label_type"] == "Raw":
                    pass
                elif configs["label_type"] == "Diff":
                    data[:, i] = diff_label(data[:, i])
                elif configs["label_type"] == "DiffStandardized":
                    data[:, i] = diff_standardize_label(data[:, i])
                elif configs["label_type"] == "Standardized":
                    data[:, i] = standardize_label(data[:, i])
                else:
                    os.rmdir(save_path)
                    raise ValueError("Unsupported label type!")

            # --- Signal-specific shaping for saving as input/label chunks ---
            if signal == 'imu_right':
                # collapse XYZ to magnitude
                data = np.sqrt(np.sum(np.square(np.vstack((data[:, 0], data[:, 1], data[:, 2]))), axis=0))
            else:
                if data.shape[1] == 1:
                    data = np.squeeze(data, axis=1)

            # --- Chunk and save primary arrays ---
            chunks = chunk_data(data, configs['clip_length'])

            if signal == 'ppg_nose':
                save_chunks(chunks, save_path + f'/{participant}_label_{signal}', chunk_idx)
            elif signal == 'imu_right':
                save_chunks(chunks, save_path + f'/{participant}_input_{signal}', chunk_idx)
            elif signal == 'ecg':
                pass  # ECG input is not used for the model.
            else:
                raise ValueError("Unsupported signal!")

            # --- Extra: per-clip labels from peaks (PPG HR class) ---
            if signal == 'ppg_nose':
                # invert as in your original code
                data_inv = np.max(data_orig) - data_orig
                sp_chunk_len = 60 * fs_ppg
                # collect peaks across full segment
                peaks_all = []
                if len(data_inv) <= sp_chunk_len:
                    peaks_all.extend(calculate_peaks(data_inv, fs_ppg))
                else:
                    for i_chunk in range(0, len(data_inv)+1 - sp_chunk_len, sp_chunk_len):
                        if i_chunk > len(data_inv) - 2 * sp_chunk_len:
                            end = i_chunk + sp_chunk_len if (len(data_inv) % sp_chunk_len) == 0 else len(data_inv)
                        else:
                            end = i_chunk + sp_chunk_len
                        window = data_inv[i_chunk:end]
                        ptmp = calculate_peaks(window, fs_ppg)
                        peaks_all.extend([p + i_chunk for p in ptmp])
                peaks_all = np.asarray(peaks_all)

                mapped_hrs_chunks = []
                n_wins = len(data_inv) // configs['clip_length']
                for i_chunk in range(n_wins):
                    start = i_chunk * configs['clip_length']
                    end = start + configs['clip_length']
                    peaks_in = peaks_all[(peaks_all >= start) & (peaks_all < end)]
                    if len(peaks_in) >= 2:
                        hr_chunk = 60 / (np.mean(np.diff(peaks_in)) / fs_ppg)
                        mapped_hr = int(round(hr_chunk))
                        mapped_hr = max(40, min(180, mapped_hr))
                    else:
                        mapped_hr = 60  # safe fallback
                    mapped_hrs_chunks.append([mapped_hr] * configs['clip_length'])

                save_chunks(np.asarray(mapped_hrs_chunks),
                            save_path + f'/{participant}_label_classhr', chunk_idx)

            # --- per-clip HRV features from ECG ---
            if signal == 'ecg':
                # windowing based on PPG/video timing
                clip_len_ppg = configs['clip_length']           # in PPG samples
                fs_ppg       = configs['fs_all']['et']          # e.g., 30 Hz
                clip_dur_s   = clip_len_ppg / float(fs_ppg)
                clip_len_ecg = int(round(clip_dur_s * fs_ecg))  # ECG samples per window

                task_len_ppg = (task_times[task][1] - task_times[task][0])  # raw PPG frames in this task
                task_len_ppg = task_len_ppg // configs['downsampling']
                if configs['upsampling'] > 1:
                    task_len_ppg = task_len_ppg * configs['upsampling'] - 2
                n_wins = task_len_ppg // clip_len_ppg

                mean_ibi_ms = np.full(n_wins, np.nan, dtype=float)

                for i in range(n_wins):
                    start = i * clip_len_ecg
                    end   = start + clip_len_ecg
                    ecg_win = np.asarray(data_orig[start:end], dtype=np.float64)

                    # run R-peak detection on THIS window only
                    r_local = pan_tompkins_rpeaks(ecg_win, fs_ecg)
                    r_local = np.asarray(r_local, dtype=int)
                    r_local = r_local[(r_local >= 0) & (r_local < ecg_win.size)]

                    if r_local.size >= 2:
                        ibis = np.diff(r_local) / float(fs_ecg) * 1000.0  # ms
                        ibis = ibis[(ibis > 250.0) & (ibis < 2500.0)]
                        if ibis.size > 0:
                            mean_ibi_ms[i] = float(np.mean(ibis))
                    # import pdb; pdb.set_trace() # to check some peaks
                # forward fill
                for j in range(1, n_wins):
                    if not np.isfinite(mean_ibi_ms[j]) and np.isfinite(mean_ibi_ms[j-1]):
                        mean_ibi_ms[j] = mean_ibi_ms[j-1]
                # backward fill
                for j in range(n_wins-2, -1, -1):
                    if not np.isfinite(mean_ibi_ms[j]) and np.isfinite(mean_ibi_ms[j+1]):
                        mean_ibi_ms[j] = mean_ibi_ms[j+1]
                # global fallback
                if not np.isfinite(mean_ibi_ms).any():
                    print("Warning: NaN in IBI features!")
                    y = np.asarray(data_orig)
                    plt.clf(); plt.figure()
                    plt.plot(y, lw=1)
                    plt.plot(rpeaks, y[rpeaks], 'o', ms=4)
                    plt.xlabel('Sample'); plt.ylabel('Amplitude')
                    plt.tight_layout()
                    plt.savefig('ecg_with_rpeaks.png', dpi=300)
                    import pdb; pdb.set_trace()
                    mean_ibi_ms[:] = 1000.0  # ~60 BPM default
                
                mean_ibi_ms = np.clip(mean_ibi_ms, 250.0, 2500.0)
                import pdb; pdb.set_trace()
                # save as 1D vector (n_wins,) — one mean IBI per PPG/video window
                save_chunks(mean_ibi_ms, save_path + f'/{participant}_label_ecg', chunk_idx)


                chunk_idx += n_wins
                continue
            chunk_idx += len(chunks)

        # --- Sanity checks: match counts to video chunks ---
        if signal in ['ppg_nose']:
            if (len(glob.glob1(save_path, f"{participant}_input_et*")) !=
                    len(glob.glob1(save_path, f"{participant}_label_{signal}*"))):
                raise ValueError(f'Number of video and PPG files do not match for participant {participant}!')
        elif signal in ['imu_right']:
            if (len(glob.glob1(save_path, f"{participant}_input_et*")) !=
                    len(glob.glob1(save_path, f"{participant}_input_{signal}*"))):
                raise ValueError(f'Number of video and IMU files do not match for participant {participant}!')
        elif signal == 'ecg':
            n_video = len(glob.glob1(save_path, f"{participant}_input_et*"))
            n_ibi   = len(glob.glob1(save_path, f"{participant}_label_ecg*"))
            if n_video != n_ibi:
                raise ValueError(
                    f'Number of video clips ({n_video}) and IBI label chunks ({n_ibi}) do not match for {participant}!'
                )
        else:
            raise ValueError("Unsupported signal!")


def mp_preprocessing_extended(participant, configs, save_path, do_video, do_timesignal):
    if do_video:
        preprocess_videos(configs, participant, save_path)
    if do_timesignal:
        preprocess_timeseries(configs, participant, save_path)
    print(f'Finished participant {participant}\n')


def main():
    # Variable parameters
    participants = ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010', '011', '012', '013',
                    '014', '015', '016', '017', '018', '019', '020', '021', '022', '023', '024', '025']
                 
    do_video = True
    do_timesignal = True
    use_mp = False  # use multiprocessing, consider memory consumption

    # Load configuration files
    cfg_path = f'./configs/preprocessing/config_preprocessing_egohrv.yml'
    with open(cfg_path, 'r') as yamlfile:
        configs = yaml.load(yamlfile, Loader=yaml.FullLoader)

    # Create folder to save preprocessed data
    configuration_overall = f'CL{configs["clip_length"]}_W{configs["w"]}_H{configs["h"]}_LabelRaw_VideoTypeRaw'
    configuration_detailed = (f'CL{configs["clip_length"]}_Down{configs["downsampling"]//configs["upsampling"]}_'
                         f'W{configs["w"]}_H{configs["h"]}_Label{configs["label_type"]}_VideoType')
    for video_type in configs["video_types"]:
        configuration_detailed += video_type
    if configs['upsampling'] > 1:
        configuration_detailed += f'_Up{configs["upsampling"]}'
    save_path = configs['preprocessed_data_path'] + f'/{configuration_overall}/{configuration_detailed}'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print(f'Saved to path: {save_path}')

    # Run preprocessing
    if use_mp:
        print('Using multiprocessing for data processing!')
        p = Pool(processes=len(participants))
        prod_x = partial(mp_preprocessing_extended, configs=configs, save_path=save_path, do_video=do_video,
                         do_timesignal=do_timesignal)
        p.map(prod_x, participants)
    else:
        for participant in participants:
            mp_preprocessing_extended(participant, configs, save_path, do_video, do_timesignal)


if __name__ == "__main__":
    main()

