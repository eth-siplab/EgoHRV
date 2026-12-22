import glob
import os
import numpy as np
import neurokit2 as nk
import scipy.signal
import yaml
import re

from sp_helper import calculate_fft_hr, calculate_peak_hr, calculate_ibis
from sp_helper import get_closest_task_category
from signal_filtering import filter_rppg, filter_ppg

from functools import partial
from multiprocessing import Pool
from scipy.signal import butter
from scipy.stats import pearsonr


def mp_main(participant, configs, win_size_hr, stride_hr, low_pass, high_pass, methods, tasks_evaluate):
    # Get general parameters
    base = "/local/data/shared/preprocessed_egoPPG/CL128_W128_H48_LabelRaw_VideoTypeRaw/CL128_Down1_W128_H48_LabelDiffStandardized_VideoTypeDiffStandardized/sp_signal"
    nose_ppg_path = os.path.join(base, f"{participant}_nose_ppg.npy")
    eyes_path = os.path.join(base, f"{participant}_et_channel_values_eyes.npy")

    # Load nose PPG signal
    if not os.path.isfile(nose_ppg_path):
        raise FileNotFoundError(f"Nose PPG signal not found at {nose_ppg_path}")
    nose_sig = np.load(nose_ppg_path)

    # Load eyes proxy (continuous)
    if not os.path.isfile(eyes_path):
        raise FileNotFoundError(f"Eyes signal not found at {eyes_path}")
    eyes_sig = np.load(eyes_path)

    # Invert eyes proxy (keep nose as-is)
    eyes_sig = np.max(eyes_sig) - eyes_sig
    import pdb; pdb.set_trace()
    # Containers
    reference_method = 'ppg_nose_peaks'
    hrs_tasks = {task: {m: [] for m in methods + [reference_method]} for task in tasks_evaluate}
    ibis_tasks = {task: {m: [] for m in methods + [reference_method]} for task in tasks_evaluate}

    fs_et = configs['fs_all']['et']
    len_nose = len(nose_sig)
    len_eyes = len(eyes_sig)
    print(f"[{participant}] len_nose={len_nose}, len_eyes={len_eyes}, fs_et={fs_et}")

    # Ensure both signals are of the same length
    min_len = min(len_nose, len_eyes)
    nose_sig = nose_sig[:min_len]
    eyes_sig = eyes_sig[:min_len]

    # Apply sliding windows
    n_wins = max(0, int((min_len - win_size_hr * fs_et) / (stride_hr * fs_et)) + 1)
    if n_wins == 0:
        print(f"[{participant}] No valid windows. Signal length: {min_len}, Required: {win_size_hr * fs_et}")
        return hrs_tasks, {}, {}

    for i_win in range(n_wins):
        win_start = i_win * stride_hr * fs_et
        win_end = win_start + win_size_hr * fs_et
        if win_end > min_len:
            break

        nose_win = nose_sig[win_start:win_end]
        eyes_win = eyes_sig[win_start:win_end]

        # Validate the eyes_win signal
        if len(eyes_win) < 2 or np.all(eyes_win == eyes_win[0]):
            print(f"[{participant}] Skipping window {i_win}: Invalid eyes_win signal.")
            continue

        # Determine task of this window by its center time
        center_sample = win_start + (win_end - win_start) // 2
        curr_task = get_closest_task_category(center_sample, win_size_hr * fs_et, configs['task_times'][participant])
        if curr_task not in tasks_evaluate:
            continue

        # Filter
        try:
            nose_filt = filter_ppg(nose_win, fs_et, 'Nose')
            eyes_filt = filter_rppg(eyes_win, fs_et, low_pass, high_pass, 'butter', ntaps=128)
        except Exception as e:
            print(f"[{participant}] Error filtering window {i_win}: {e}")
            continue

        # Validate the filtered signal
        if len(eyes_filt) < 2 or np.all(eyes_filt == eyes_filt[0]):
            print(f"[{participant}] Skipping window {i_win}: Invalid filtered eyes signal.")
            continue

        # HRs
        try:
            hr_nose = calculate_peak_hr(nose_filt, fs_et)
            hr_eyes = calculate_peak_hr(eyes_filt, fs_et)
        except Exception as e:
            print(f"[{participant}] Error calculating HR for window {i_win}: {e}")
            continue

        # Convert HR to IBI (ms)
        ibi_nose = 60000.0 / hr_nose if hr_nose > 0 else 0  # Use 0 for invalid HRs
        ibi_eyes = 60000.0 / hr_eyes if hr_eyes > 0 else 0  # Use 0 for invalid HRs

        # Store IBIs
        hrs_tasks[curr_task][reference_method].append(ibi_nose)
        hrs_tasks['all'][reference_method].append(ibi_nose)
        ibis_tasks[curr_task][reference_method].append(ibi_nose)
        ibis_tasks['all'][reference_method].append(ibi_nose)
        if 'rppg_peaks' in methods:
            hrs_tasks[curr_task]['rppg_peaks'].append(ibi_eyes)
            hrs_tasks['all']['rppg_peaks'].append(ibi_eyes)
            ibis_tasks[curr_task]['rppg_peaks'].append(ibi_eyes)
            ibis_tasks['all']['rppg_peaks'].append(ibi_eyes)

    # Calculate SDNN and RMSSD for each task and method
    sdnn_tasks = {task: {m: 0 for m in methods + [reference_method]} for task in tasks_evaluate}
    rmssd_tasks = {task: {m: 0 for m in methods + [reference_method]} for task in tasks_evaluate}

    for task in tasks_evaluate + ['all']:
        for method in methods + [reference_method]:
            ibis = np.asarray(ibis_tasks[task][method], dtype=float)
            if len(ibis) > 1:
                # SDNN: Standard deviation of IBIs
                sdnn_tasks[task][method] = np.std(ibis, ddof=1)
                # RMSSD: Root mean square of successive differences
                rmssd_tasks[task][method] = np.sqrt(np.mean(np.diff(ibis) ** 2))

    return hrs_tasks, sdnn_tasks, rmssd_tasks


# ToDos: use of prev_hr and acc_magn for hr calculation, troika and curve tracing approach
def main():
    # Variable parameters
    participants = ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010', '011', '012', '013', '014',
                    '015', '016', '017', '018', '019', '020', '021', '022', '023', '024', '025']
    participants = ['001']
    # Compare nose vs eyes
    methods = ['rppg_peaks']  # compared against reference nose peaks inside mp_main
    tasks_evaluate = ['video', 'office', 'kitchen', 'dancing', 'bike', 'walking', 'all']
    win_size_hr = 4
    stride_hr = 4
    low_pass = 0.6
    high_pass = 3.00
    use_mp = False

    with open('./configs/preprocessing/config_preprocessing_egoppg.yml', 'r') as yamlfile:
        configs = yaml.load(yamlfile, Loader=yaml.FullLoader)

    # Names for printing
    configs.setdefault("method_names", {})
    configs["method_names"].setdefault("rppg_peaks", "Eyes (rPPG peaks)")
    configs["method_names"].setdefault("ppg_nose_peaks", "Nose (peaks)")

    # Run main function over all participants
    if use_mp:
        print('Using multiprocessing for data processing!')
        p = Pool(processes=2 * len(participants))
        prod_x = partial(mp_main, configs=configs, win_size_hr=win_size_hr, stride_hr=stride_hr, low_pass=low_pass,
                         high_pass=high_pass, methods=methods, tasks_evaluate=tasks_evaluate)
        results_participants = p.map(prod_x, participants)
    else:
        results_participants = []
        for participant in participants:
            results_participants.append(mp_main(participant, configs, win_size_hr, stride_hr, low_pass, high_pass,
                                                methods, tasks_evaluate))

    # Print results over all participants for each task and method
    rounding_digits = 2
    print('=========================================================================================================\n')
    for task in tasks_evaluate:
        for method in methods:
            # Collect results across participants
            hr_all_part, sdnn_all_part, rmssd_all_part = [], [], []
            hr_per_part = {participant: None for participant in participants}
            sdnn_per_part = {participant: None for participant in participants}
            rmssd_per_part = {participant: None for participant in participants}
            mae_hr_all, mape_hr_all, rmse_hr_all, pearson_hr_all = [], [], [], []
            mae_sdnn_all, mape_sdnn_all = [], []
            mae_rmssd_all, mape_rmssd_all = [], []
            for results_participant in results_participants:
                hr_vals = results_participant[0][task][method]
                sdnn_vals = results_participant[1][task][method]
                rmssd_vals = results_participant[2][task][method]
                hr_ref = results_participant[0][task]['ppg_nose_peaks']
                sdnn_ref = results_participant[1][task]['ppg_nose_peaks']
                rmssd_ref = results_participant[2][task]['ppg_nose_peaks']

                # Calculate HR metrics
                mae_hr = np.mean(np.abs(np.array(hr_vals) - np.array(hr_ref)))
                mape_hr = np.mean(np.abs((np.array(hr_vals) - np.array(hr_ref)) / np.array(hr_ref))) * 100
                rmse_hr = np.sqrt(np.mean((np.array(hr_vals) - np.array(hr_ref)) ** 2))
                pearson_hr = pearsonr(hr_vals, hr_ref)[0] if len(hr_vals) > 1 else 0
                mae_hr_all.append(mae_hr)
                mape_hr_all.append(mape_hr)
                rmse_hr_all.append(rmse_hr)
                pearson_hr_all.append(pearson_hr)

                # Calculate MAE and MAPE for SDNN
                mae_sdnn = abs(sdnn_vals - sdnn_ref)
                mape_sdnn = abs((sdnn_vals - sdnn_ref) / sdnn_ref) * 100 if sdnn_ref != 0 else 0
                mae_sdnn_all.append(mae_sdnn)
                mape_sdnn_all.append(mape_sdnn)

                # Calculate MAE and MAPE for RMSSD
                mae_rmssd = abs(rmssd_vals - rmssd_ref)
                mape_rmssd = abs((rmssd_vals - rmssd_ref) / rmssd_ref) * 100 if rmssd_ref != 0 else 0
                mae_rmssd_all.append(mae_rmssd)
                mape_rmssd_all.append(mape_rmssd)

                hr_all_part.append(hr_vals)
                sdnn_all_part.append(sdnn_vals)
                rmssd_all_part.append(rmssd_vals)
                idx = results_participants.index(results_participant)
                pid = participants[idx]
                hr_per_part[pid] = round(np.mean(hr_vals), rounding_digits)
                sdnn_per_part[pid] = round(sdnn_vals, rounding_digits)
                rmssd_per_part[pid] = round(rmssd_vals, rounding_digits)

            pretty = configs["method_names"].get(method, method)
            # Print HR metrics
            print(f'All participants, {task}: Mean MAE for HR with {pretty}: '
                  f'{round(np.nanmean(mae_hr_all), rounding_digits)}')
            print(f'All participants, {task}: Mean MAPE for HR with {pretty}: '
                  f'{round(np.nanmean(mape_hr_all), rounding_digits)}%')
            print(f'All participants, {task}: Mean RMSE for HR with {pretty}: '
                  f'{round(np.nanmean(rmse_hr_all), rounding_digits)}')
            print(f'All participants, {task}: Mean Pearson correlation for HR with {pretty}: '
                  f'{round(np.nanmean(pearson_hr_all), rounding_digits)}')

            # Print SDNN metrics
            print(f'All participants, {task}: All SDNNs with {pretty}: {sdnn_per_part}')
            print(f'All participants, {task}: Mean SDNN+-STD with {pretty}: '
                  f'{round(np.nanmean(sdnn_all_part), rounding_digits)} +- '
                  f'{round(np.nanstd(sdnn_all_part), rounding_digits)}')

            # Print RMSSD metrics
            print(f'All participants, {task}: All RMSSDs with {pretty}: {rmssd_per_part}')
            print(f'All participants, {task}: Mean RMSSD+-STD with {pretty}: '
                  f'{round(np.nanmean(rmssd_all_part), rounding_digits)} +- '
                  f'{round(np.nanstd(rmssd_all_part), rounding_digits)}')

            # Print MAE and MAPE for SDNN
            print(f'All participants, {task}: Mean MAE for SDNN with {pretty}: '
                  f'{round(np.nanmean(mae_sdnn_all), rounding_digits)}')
            print(f'All participants, {task}: Mean MAPE for SDNN with {pretty}: '
                  f'{round(np.nanmean(mape_sdnn_all), rounding_digits)}%')

            # Print MAE and MAPE for RMSSD
            print(f'All participants, {task}: Mean MAE for RMSSD with {pretty}: '
                  f'{round(np.nanmean(mae_rmssd_all), rounding_digits)}')
            print(f'All participants, {task}: Mean MAPE for RMSSD with {pretty}: '
                  f'{round(np.nanmean(mape_rmssd_all), rounding_digits)}%')

        print('\n===================================================================================================\n')


if __name__ == "__main__":
    main()
