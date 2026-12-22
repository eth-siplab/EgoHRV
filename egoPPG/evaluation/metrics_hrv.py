import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from tqdm import tqdm
from scipy.stats import pearsonr

from utils import get_task_chunk_list


def calculate_metrics_hrv(predictions_ppg, labels_ibi, config, evaluation_file_path, used_epoch, metrics, i_label):
    """Evaluate mean IBI (ms): mean(IBI_from_pred_PPG) vs mean(ECG-label-IBI), handling NaNs in labels."""

    def dict_to_sorted_list(d):
        # returns list of CPU numpy arrays in clip order
        items = sorted(d.items(), key=lambda kv: kv[0])
        arrs = []
        for _, v in items:
            a = v.detach().cpu().numpy()
            arrs.append(a.squeeze())
        return arrs

    def ppg_to_ibi_ms(ppg_1d, fs):
        y = np.asarray(ppg_1d, float).ravel()
        if y.size < 3:
            return np.array([], float)
        # simple peak picking: threshold + min distance (200 ms)
        thr = np.nanmean(y) + 0.5 * np.nanstd(y)
        min_dist = max(1, int(0.2 * fs))
        peaks = []
        i = 1
        while i < len(y) - 1:
            if y[i] > thr and y[i] > y[i-1] and y[i] >= y[i+1]:
                if not peaks or (i - peaks[-1]) >= min_dist:
                    peaks.append(i)
                    i += min_dist
                    continue
            i += 1
        peaks = np.asarray(peaks, int)
        if peaks.size < 2:
            return np.array([], float)
        return np.diff(peaks) / float(fs) * 1000.0  # ms

    FS_PPG = getattr(config, "FS_PPG", 30)

    predict_mean_ibi_all = {task: [] for task in config.TASKS_EVALUATE}
    gt_mean_ibi_all      = {task: [] for task in config.TASKS_EVALUATE}
    pearson_all          = {task: [] for task in config.TASKS_EVALUATE}

    for participant in tqdm(predictions_ppg.keys(), ncols=80):
        preds_clips  = dict_to_sorted_list(predictions_ppg[participant])
        labels_clips = dict_to_sorted_list(labels_ibi[participant])  # shape (K,) with NaNs
        assert len(preds_clips) == len(labels_clips), "Pred/label clip count mismatch"

        # Build per-clip task list if subset used
        tasks_for_clip = ["overall"] * len(preds_clips)
        if len(config.TASKS_TO_USE) > 0:
            tcl = get_task_chunk_list(config, participant)  # has 'keep' and 'task_names'
            clip_tasks = [tcl['task_names'][i] for i,k in enumerate(tcl['keep']) if k == 1]
            assert len(clip_tasks) == len(preds_clips), "Task list and clips mismatch"
            tasks_for_clip = clip_tasks

        # per-participant accumulators for Pearson
        part_pred = {task: [] for task in config.TASKS_EVALUATE}
        part_gt   = {task: [] for task in config.TASKS_EVALUATE}

        for clip_ppg, clip_ibi_label, task in zip(preds_clips, labels_clips, tasks_for_clip):
            # derive IBI from predicted PPG
            ibi_pred = ppg_to_ibi_ms(clip_ppg, FS_PPG)
            mean_ibi_pred = np.nan if ibi_pred.size == 0 else float(np.nanmean(ibi_pred))

            # label mean IBI (ignore NaNs)
            mean_ibi_label = float(np.nanmean(clip_ibi_label)) if np.isfinite(clip_ibi_label).any() else np.nan

            # store overall
            predict_mean_ibi_all['overall'].append(mean_ibi_pred)
            gt_mean_ibi_all['overall'].append(mean_ibi_label)
            part_pred['overall'].append(mean_ibi_pred)
            part_gt['overall'].append(mean_ibi_label)

            # store per task if available
            if len(config.TASKS_TO_USE) > 0:
                predict_mean_ibi_all[task].append(mean_ibi_pred)
                gt_mean_ibi_all[task].append(mean_ibi_label)
                part_pred[task].append(mean_ibi_pred)
                part_gt[task].append(mean_ibi_label)

        # Pearson per participant per task (mask joint finite)
        for task in config.TASKS_EVALUATE:
            a = np.asarray(part_gt[task], float)
            b = np.asarray(part_pred[task], float)
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() > 1:
                pearson_all[task].append(pearsonr(a[m], b[m])[0])

    # Aggregate metrics
    write_mode = 'w' if i_label == 0 else 'a'
    metrics_out = {task: {metric: None for metric in metrics} for task in config.TASKS_EVALUATE}
    with open(evaluation_file_path, write_mode) as f:
        f.write(f'Used Epoch: {used_epoch}')
        print(f'Used Epoch: {used_epoch}')
        for task in config.TASKS_EVALUATE:
            f.write(f'\nTask: {task}')
            print(f'\nTask: {task}')
            gt = np.asarray(gt_mean_ibi_all[task], float)
            pr = np.asarray(predict_mean_ibi_all[task], float)

            # finite mask, then slice
            mask = np.isfinite(gt) & np.isfinite(pr)
            gt, pr = gt[mask], pr[mask]
            n = len(pr)

            for metric in metrics:
                if n == 0:
                    result = np.nan
                elif metric == "MAE":
                    result = float(np.nanmean(np.abs(pr - gt)))
                elif metric == "RMSE":
                    result = float(np.sqrt(np.nanmean((pr - gt)**2)))
                elif metric == "MAPE":
                    nz = gt != 0                     # << recompute on sliced arrays
                    result = (float(np.nanmean(np.abs((pr[nz] - gt[nz]) / gt[nz])) * 100)
                            if nz.any() else np.nan)
                elif metric == "Pearson":
                    result = float(np.nanmean(pearson_all[task]))
                else:
                    raise ValueError("Wrong Test Metric Type")
                metrics_out[task][metric] = result
                se = (np.sqrt((1 - result**2) / (n - 2)) if metric == "Pearson" and n > 2
                      else (np.std(np.abs(pr - gt)) / np.sqrt(n) if n > 1 else np.nan))
                print(f"{metric} (mean IBI): {np.round(result, 2)} +/- {np.round(se, 2)}")
                f.write(f"\n{metric} (mean IBI): {np.round(result, 2)} +/- {np.round(se, 2)}")
    return metrics_out
