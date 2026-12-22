import os, glob
import json
from zipfile import Path
import numpy as np
import math
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from pathlib import Path
import pickle, gzip

from ml.models.PhysNetSA import PhysNetSA
from ml.models.PhysNetSA_hrv import PhysNetSA_hrv
from ml.models.UNet import UNET_1D_simp, UNET_1D_simp_noimu
from ml.trainer.BaseTrainer import BaseTrainer
from tqdm import tqdm

from scipy import signal
from scipy.signal import butter, filtfilt, detrend
from evaluation.post_process import _calculate_peak_hr
import neurokit2 as nk

def _reform_data_from_dict(data, flatten=True):
    """Helper func for calculate metrics: reformat predictions and labels from dicts. """
    sort_data = sorted(data.items(), key=lambda x: x[0])
    sort_data = [i[1] for i in sort_data]
    sort_data = torch.cat(sort_data, dim=0)

    if flatten:
        sort_data = np.reshape(sort_data.cpu(), (-1))
    else:
        sort_data = np.array(sort_data.cpu())

    return sort_data

class PhysNetSA_hrv_Trainer(BaseTrainer):
    def __init__(self, config, data_loader, trainer_params):
        """Inits parameters from args and the writer for TensorboardX."""
        super().__init__()
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.cv_split = trainer_params['cv_split']
        self.fig_all = trainer_params['fig_all']
        self.spec_all = trainer_params['spec_all']
        self.model_dir = trainer_params['model_dir']
        self.log_training_dir = trainer_params['log_training_dir']
        self.log_testing_dir = trainer_params['log_testing_dir']
        self.test_metrics = trainer_params['test_metrics']
        self.no_labels = config.INFERENCE.NO_LABELS
        device_ids_list = list(range(int(config.DEVICE[-1]), int(config.DEVICE[-1]) + config.NUM_OF_GPU_TRAIN))
        self.model = PhysNetSA_hrv(frames=config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH, in_channels=1).to(self.device)
        if len(device_ids_list) > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=device_ids_list)

        if config.TOOLBOX_MODE == "train_and_test":
            self.loss_model = torch.nn.MSELoss()
            self.optimizer = optim.Adam(self.model.parameters(), lr=config.TRAIN.LR)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=len(data_loader["train"]))
        elif config.TOOLBOX_MODE == "only_test":
            pass
        else:
            raise ValueError("PhysNet trainer initialized in incorrect toolbox mode!")   

    def train(self, data_loader):
        """Training routine for model"""
        if data_loader["train"] is None:
            raise ValueError("No data for train")

        mean_training_losses = []
        mean_valid_losses = []
        lrs = []
        for epoch in range(self.max_epoch_num):
            print('')
            print(f"====Training Epoch: {epoch}====")
            running_loss = 0.0
            # train_loss = []

            self.model.train()
            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                label = batch[1][0].to(self.device)
                pred = self.model(batch[0][0].to(self.device))
                if self.config.LABEL_SIGNALS[0] != 'classhr':
                    label = (label - torch.mean(label)) / torch.std(label)  # normalize
                    pred = (pred - torch.mean(pred)) / torch.std(pred)  # normalize

                loss = self.loss_model(pred, label)
                running_loss += loss.item()

                # Adjust optimizer and learning rate
                lrs.append(self.scheduler.get_last_lr())
                loss.backward()  # compute gradients
                self.optimizer.step()  # tell optimizer the gradients
                self.optimizer.zero_grad()  # reset gradients
                self.scheduler.step()
                tbar.set_postfix(loss=loss.item())

            # Append mean training loss and save model of current epoch
            # mean_training_losses.append(np.mean(train_loss))
            self.save_model(self.model_dir, self.model, self.cv_split, epoch)

            # Calculate validation loss if not just last epoch is used for testing
            if not self.config.TEST.USE_LAST_EPOCH: 
                valid_loss = self.valid(data_loader)
                mean_valid_losses.append(valid_loss)
                print('validation loss: ', valid_loss)
                if self.min_valid_loss is None:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
                elif valid_loss < self.min_valid_loss:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))

        if not self.config.TEST.USE_LAST_EPOCH:
            print("Best trained epoch: {}, min_val_loss: {}".format(self.best_epoch, self.min_valid_loss))
        # if self.config.TRAIN.PLOT_LOSSES_AND_LR:
        #     self.plot_losses_and_lrs(mean_training_losses, mean_valid_losses, lrs, self.config, self.log_training_dir,
        #                              self.cv_split)

        # Save file with best epoch
        best_epochs_path = self.log_training_dir + f'/cv{self.cv_split}_best_epoch.npy'
        np.save(best_epochs_path, np.asarray(self.best_epoch))

    def valid(self, data_loader):
        """ Runs the model on valid sets."""
        if data_loader["valid"] is None:
            raise ValueError("No data for valid")

        print('')
        print("====Validating===")
        valid_loss = []
        self.model.eval()
        valid_step = 0
        with torch.no_grad():
            if self.config.LABEL_SIGNALS[self.config.LABEL_VALID] in ['ppg_nose', 'classhr']:
                vbar = tqdm(data_loader["valid"], ncols=80)
                for idx, batch in enumerate(vbar):
                    vbar.set_description("Validation")
                    label = batch[1][0].to(self.device)
                    pred = self.model(batch[0][0].to(self.device))

                    if self.config.LABEL_SIGNALS[0] != 'classhr':
                        label = (label - torch.mean(label)) / torch.std(label)  # normalize
                        pred = (pred - torch.mean(pred)) / torch.std(pred)  # normalize

                    loss = self.loss_model(pred, label)
                    valid_loss.append(loss.item())
                    valid_step += 1
                    vbar.set_postfix(loss=loss.item())
            else:
                raise ValueError("Label signal error! Please check label signal.")

            valid_loss = np.asarray(valid_loss)

        return np.mean(valid_loss)

    def test(self, data_loader):
        """ Model evaluation on the testing dataset."""
        if data_loader["test"] is None:
            raise ValueError("No data for test")
        print("\n===Testing===")

        # Load model specified in config file
        model_path, used_epoch = self.get_model_path(self.config, self.model_dir, self.log_training_dir, self.cv_split,
                                                     self.max_epoch_num, self.best_epoch)
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

        # Predict
        predictions = {label_signal: {} for label_signal in self.config.LABEL_SIGNALS}
        labels = {label_signal: {} for label_signal in self.config.LABEL_SIGNALS}
        # ---- added: ensure an 'ibi' bucket exists in labels ----
        if 'ibi' not in labels:
            labels['ibi'] = {}

        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()
        with torch.no_grad():
            tbar = tqdm(data_loader["test"], ncols=80)
            for _, batch in enumerate(tbar):
                batch_size = batch[0][0].shape[0]
                pred = self.model(batch[0][0].to(self.config.DEVICE))

                if self.no_labels:
                    label_ppg = pred
                    label_ecg = None
                else:
                    label_ppg = batch[1][0].to(self.config.DEVICE)                 # GT PPG (if used)
                    label_ecg = batch[1][1] if (len(batch[1]) > 1) else None       # ECG/IBI label

                for idx in range(batch_size):
                    subj_index = batch[2][idx]
                    sort_index = int(batch[3][idx])

                    if subj_index not in predictions[self.config.LABEL_SIGNALS[0]].keys():
                        # init all label_signal trees for this subject
                        for label_signal in self.config.LABEL_SIGNALS:
                            predictions[label_signal][subj_index] = dict()
                            labels[label_signal][subj_index] = dict()

                    # store PPG prediction + (optional) PPG label
                    predictions[self.config.LABEL_SIGNALS[0]][subj_index][sort_index] = pred[idx]
                    labels[self.config.LABEL_SIGNALS[0]][subj_index][sort_index]      = label_ppg[idx]

                    # --- minimal addition: store ECG/IBI under 'ecg' so HRV eval matches counts ---
                    if ('ecg' in labels) and (label_ecg is not None):
                        labels['ecg'][subj_index][sort_index] = label_ecg[idx]

        # Evaluate
        results = self.evaluate_predictions(
            predictions, labels, self.config, self.log_testing_dir, self.cv_split,
            used_epoch, self.test_metrics, self.fig_all, self.spec_all
        )
        return results

    def test_hrv(self, data_loader):
        print("\n===Second stage training and testing===")
        # Load model specified in config file
        model_path, used_epoch = self.get_model_path(self.config, self.model_dir, self.log_training_dir, self.cv_split,
                                                     self.max_epoch_num, self.best_epoch)
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

        # Predict
        predictions = {label_signal: {} for label_signal in self.config.LABEL_SIGNALS}
        labels = {label_signal: {} for label_signal in self.config.LABEL_SIGNALS}
        # extra buckets for IMU (not part of LABEL_SIGNALS)
        predictions['imu'] = {}
        labels['imu']      = {}     
        labels['ppg_nose'] = {}   
        if 'ibi' not in labels:
            labels['ibi'] = {}

        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()
        
        if self.config.SPLIT_METHOD == 'cross_dataset': # egoexo4d does not have IBI labels
            pass
        elif self.config.SPLIT_METHOD == 'kfold':
            dump_sequences(self.model, data_loader["train"], self.config.DEVICE, save_dir="dump/train", fs=30, use_labels=True, cv_split=self.cv_split)
            dump_sequences(self.model, data_loader["valid"], self.config.DEVICE, save_dir="dump/valid", fs=30, use_labels=True, cv_split=self.cv_split)
            #
            pids_train = pids_from_loader(data_loader["train"])
            pids_valid = pids_from_loader(data_loader["valid"])
            # Create base directories
            base_dir_train = os.path.join("dump/train", str(self.cv_split))
            base_dir_valid = os.path.join("dump/valid", str(self.cv_split))
            # Load Dalia
            dalia_dir = os.path.join("dump/npz_out")
            dalia_full = DaliaPairsDataset(dalia_dir)

            # 2) 80/20 random split (window-level) — deterministic
            N = len(dalia_full)
            valN = max(1, int(0.10 * N))
            trainN = N - valN
            g = torch.Generator().manual_seed(42)
            dalia_tr, dalia_val = random_split(dalia_full, [trainN, valN], generator=g)        
            #
            train_ds = UNetPairsDataset(base_dir_train, pids_train, win_len_samples=128, hop_samples=128, fs_in=30, require_imu=True)
            val_ds   = UNetPairsDataset(base_dir_valid, pids_valid, win_len_samples=128, hop_samples=128, fs_in=30, require_imu=True)
            
        secondModel = UNET_1D_simp(input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1).cuda(self.config.DEVICE)
        # secondModel = UNET_1D_simp_noimu(input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1).cuda(self.config.DEVICE)
        # print parameter size
        print('Second stage model parameters:', sum(p.numel() for p in secondModel.parameters() if p.requires_grad))

        if os.path.isfile("real_best_unet_ibi.pth"):
            print(f"[UNet-IBI] Loading pretrained checkpoint")
            secondModel = load_state_safely(secondModel, "real_best_unet_ibi.pth", device=self.config.DEVICE)
            secondModel.eval()
            trained_model = secondModel
        else:
            # only initialize bias when training from scratch
            with torch.no_grad():
                if secondModel.out_linear.bias is not None:
                    secondModel.out_linear.bias.fill_(0.9)   # init to 0.9 sec IBI (66 BPM)

            # Pre train
            trained_model = train_secondStage(secondModel, dalia_tr, val_ds, sec_val=dalia_val, epochs=10, lr=5e-4, device=self.config.DEVICE, prefetch_factor=6, persistent=True, use_amp=True, multi_gpu=True)

        with torch.no_grad():
            tbar = tqdm(data_loader["test"], ncols=80)
            for _, batch in enumerate(tbar):
                batch_size = batch[0][0].shape[0]
                pred = self.model(batch[0][0].to(self.config.DEVICE))
                imu = batch[0][1].to(self.config.DEVICE)
                
                if self.no_labels:
                    label_ppg = pred
                    label_ecg = None
                else:
                    label_ppg = batch[1][0].to(self.config.DEVICE)                 # GT PPG (if used)
                    label_ecg = batch[1][1] if (len(batch[1]) > 1) else None       # ECG/IBI label
                    if torch.any(torch.isnan(label_ecg)):
                        print("Warning: NaN in ECG/IBI labels!")
                        import pdb; pdb.set_trace()

                for idx in range(batch_size):
                    subj_index = batch[2][idx]
                    sort_index = int(batch[3][idx])

                    if subj_index not in predictions[self.config.LABEL_SIGNALS[0]].keys():
                        # init all label_signal trees for this subject
                        for label_signal in self.config.LABEL_SIGNALS:
                            predictions[label_signal][subj_index] = dict()
                            labels[label_signal][subj_index] = dict()
                        predictions['imu'][subj_index] = {}
                        labels['imu'][subj_index]      = {}

                    # store PPG prediction + (optional) PPG label
                    predictions[self.config.LABEL_SIGNALS[0]][subj_index][sort_index] = pred[idx]
                    labels[self.config.LABEL_SIGNALS[0]][subj_index][sort_index]      = label_ppg[idx]

                    # store IMU (same value in predictions/labels buckets so counts line up)
                    predictions['imu'][subj_index][sort_index] = imu[idx].detach().cpu()
                    labels['imu'][subj_index][sort_index]      = imu[idx].detach().cpu()                    

                    # --- minimal addition: store ECG/IBI under 'ecg' so HRV eval matches counts ---
                    if ('ecg' in labels) and (label_ecg is not None):
                        labels['ecg'][subj_index][sort_index] = label_ecg[idx].unsqueeze(0) 

        # predictions[label_signal], labels[label_signal],
        # config, 'ppg', evaluation_file_path, used_epoch,
        predictions = predictions['ppg_nose']
        imu = labels['imu']
        ecg = labels['ecg'] if ('ecg' in labels) else None
        # labels = labels['ppg_nose']
        signal_name = 'ppg'
        # Better evaluate
        pred_hr_by_pid   = {}   # participant -> np.ndarray [n_full]
        pred_hr_logvar_by_pid = {}  # participant -> np.ndarray [n_full]
        real_hr_by_pid   = {}   # participant -> np.ndarray [n_full]
        ppg_hr_by_pid    = {}   # optional baseline from peaks

        pred_ibi_by_pid  = {}  
        real_ibi_by_pid  = {}
        ppg_ibi_by_pid   = {}  
        # import pdb; pdb.set_trace()
        #
        # tiny converter: tensors -> CPU numpy; recurse through dict/list/tuple
        try:
            def to_plain(x):
                if isinstance(x, torch.Tensor): return x.detach().cpu().numpy()  # use .tolist() if you want pure Python
                if isinstance(x, dict):  return {k: to_plain(v) for k, v in x.items()}
                if isinstance(x, list):  return [to_plain(v) for v in x]
                if isinstance(x, tuple): return tuple(to_plain(v) for v in x)
                return x
        except Exception:
            def to_plain(x):
                if isinstance(x, dict):  return {k: to_plain(v) for k, v in x.items()}
                if isinstance(x, list):  return [to_plain(v) for v in x]
                if isinstance(x, tuple): return tuple(to_plain(v) for v in x)
                return x

        base = Path("data")
        base.mkdir(parents=True, exist_ok=True)

        # ensure we save a simple dict for ppg_nose
        ppg_src = labels.get("ppg_nose", {})
        ppg_nose = {p: ppg_src.get(p) for p in predictions.keys()}

        predictions_plain = to_plain(predictions)
        ecg_plain = None if ecg is None else to_plain(ecg)

        with gzip.open(base / "predictions_raw.pkl.gz", "wb") as f:
            pickle.dump(predictions_plain, f, protocol=4)

        with gzip.open(base / "ecg_raw.pkl.gz", "wb") as f:
            pickle.dump(ecg_plain, f, protocol=4)

        with gzip.open(base / "ppg_nose_raw.pkl.gz", "wb") as f:
            pickle.dump(ppg_nose, f, protocol=4)
        #
        # import pdb; pdb.set_trace()
        rmssd_pred_by_pid = {}
        rmssd_real_by_pid = {}
        rmssd_ppg_by_pid  = {}

        labels_dict = {
            "Novice": 0,
            "Early Expert": 1,
            "Intermediate Expert": 2,
            "Late Expert": 3,
        }
        proficiency_by_take = {}
        annotations_dir = Path(self.config.DATA_PATH) / "EgoExo4D" / "annotations"
        for split_name in ("train", "val"):
            annotation_path = annotations_dir / f"proficiency_demonstrator_{split_name}.json"
            if not annotation_path.is_file():
                continue
            with annotation_path.open("r") as f:
                annotations = json.load(f)["annotations"]
            for annotation in annotations:
                take_name = annotation["video_paths"]["ego"].split("/")[1]
                proficiency_by_take[take_name] = labels_dict[annotation["proficiency_score"]]

        for participant in tqdm(predictions.keys(), ncols=80):
            prediction = _reform_data_from_dict(predictions[participant])
            imu_seq    = _reform_data_from_dict(imu[participant])
            ibi_seq    = _reform_data_from_dict(ecg[participant]) if (ecg is not None) else None

            prediction = prediction - prediction.mean() 

            prediction = detrend(np.cumsum(prediction))
     
            k = max(3, int(1.0*30) | 1)         
            w = np.ones(k, dtype=np.float32) / k
            ma = np.convolve(prediction, w, mode='same')
            prediction = prediction - ma

            sos = signal.butter(2, [0.5, 8], btype="bandpass", fs=30, output="sos")
            prediction = signal.sosfiltfilt(sos, prediction.astype(np.float64))
            # prediction = filtfilt(b, a, np.double(prediction))
            
            # --- windowing (non-overlapping) ---
            W = 128
            n_full = len(prediction) // W
            if n_full == 0:
                continue

            pred_mat = prediction[:n_full * W].reshape(n_full, W)

            # --- PPG peak HR per window (simple loop; uses slicing only) ---
            hr_pred_ppg_vec = []
            for k in range(n_full):
                w = pred_mat[k]  # 1D window
                hr_ppg, _ = _calculate_peak_hr(w, fs=30, show_plots=False)
                hr_pred_ppg_vec.append(float(hr_ppg))
            hr_pred_ppg_vec = np.asarray(hr_pred_ppg_vec, dtype=np.float32)
            ppg_ibi_vec = np.divide(60000.0, hr_pred_ppg_vec, out=np.full_like(hr_pred_ppg_vec, np.nan), where=hr_pred_ppg_vec>0)

            # apply z norm
            pred_mat = (pred_mat - pred_mat.mean(axis=1, keepdims=True)) / (pred_mat.std(axis=1, keepdims=True) + 1e-6)
            imu_mat  = imu_seq[:n_full * W].reshape(n_full, W)
            # store imu windows
            if 'imu_win_by_pid' not in locals():
                imu_win_by_pid = {}

            imu_win_by_pid[participant] = np.asarray(imu_mat, dtype=np.float32)

            # align IBI to windows (1 IBI per window)
            if ibi_seq is None:
                real_ibi_vec = np.zeros((n_full,), dtype=np.float32)
                real_hr_vec  = np.zeros((n_full,), dtype=np.float32)
            else:
                real_ibi_vec = np.asarray(ibi_seq[:n_full], dtype=np.float32)
                real_hr_vec = 60000.0 / real_ibi_vec  # BPM

            # --- model batch ---
            pred_np = np.ascontiguousarray(pred_mat, dtype=np.float32)
            imu_np  = np.ascontiguousarray(imu_mat,  dtype=np.float32)

            pred_t = torch.from_numpy(pred_np).to(self.config.DEVICE).unsqueeze(1)   
            imu_t  = torch.from_numpy(imu_np).to(self.config.DEVICE).unsqueeze(1)

            with torch.no_grad():
                pred_t = ppg_window_to_spectrum(pred_t)
                imu_t  = ppg_window_to_spectrum(imu_t)
                mu_s, hr_logvar = trained_model(pred_t, imu_t)                 # expect [B] or [B,1]
            # convert for reporting
            mu_s = mu_s.detach().float().view(-1).cpu().numpy()          # seconds
            mu_ms = mu_s * 1000.0                                        # milliseconds
            hr_logvar = hr_logvar.detach().float().view(-1).cpu().numpy()
            hr_pred_vec = 60000.0 / mu_ms

            # --- collect ---
            pred_hr_by_pid[participant] = hr_pred_vec.astype(np.float32)
            real_hr_by_pid[participant] = real_hr_vec.astype(np.float32)
            ppg_hr_by_pid[participant]  = hr_pred_ppg_vec.astype(np.float32)

            pred_ibi_by_pid[participant] = mu_ms.astype(np.float32)     
            pred_hr_logvar_by_pid[participant] = hr_logvar.astype(np.float32)   
            real_ibi_by_pid[participant] = real_ibi_vec.astype(np.float32)   
            ppg_ibi_by_pid[participant]  = ppg_ibi_vec.astype(np.float32)    

            # TimeSformer consumes alternating predicted-HR and log-variance
            # points: [hr_0, logvar_0, hr_1, logvar_1, ...].
            hrv_output_dir = (
                Path(self.config.FILE_PATH)
                / "Projects"
                / "HRV_ego"
                / "predicted_hrs_v"
                / "egoPPG"
                / self.config.TEST.DATA.DATASET
            )
            hrv_output_dir.mkdir(parents=True, exist_ok=True)
            hrv_points = np.column_stack(
                (pred_hr_by_pid[participant], pred_hr_logvar_by_pid[participant])
            ).reshape(-1).astype(np.float32)
            np.save(hrv_output_dir / f"{participant}_hrs.npy", hrv_points)
            if participant not in proficiency_by_take:
                raise KeyError(f"No proficiency annotation found for EgoExo take {participant}")
            np.save(
                hrv_output_dir / f"{participant}_label.npy",
                np.asarray(proficiency_by_take[participant], dtype=np.int64),
            )

            # Rolling mean 60s IBI 
            mean60_pred_by_pid = _rolling_mean_ibi_ms(pred_ibi_by_pid, fs=30, win_len=128, block_seconds=60)
            mean60_real_by_pid = _rolling_mean_ibi_ms(real_ibi_by_pid, fs=30, win_len=128, block_seconds=60)
            mean60_ppg_by_pid  = _rolling_mean_ibi_ms(ppg_ibi_by_pid,  fs=30, win_len=128, block_seconds=60)
            # Build 3-min HRV blocks from 4.27s-window IBIs
            sdnn_pred_by_pid  = _blocks_from_ibi_dict(pred_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn")
            sdnn_real_by_pid  = _blocks_from_ibi_dict(real_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn")
            sdnn_ppg_by_pid   = _blocks_from_ibi_dict(ppg_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn") 
            rmssd_ppg_by_pid[participant]  = _blocks_from_ibi_dict({participant: ppg_ibi_by_pid[participant]}, fs=30, win_len=128, block_minutes=3, stat="rmssd")[participant]
            rmssd_pred_by_pid[participant] = _blocks_from_ibi_dict({participant: pred_ibi_by_pid[participant]}, fs=30, win_len=128, block_minutes=3, stat="rmssd")[participant]
            rmssd_real_by_pid[participant] = _blocks_from_ibi_dict({participant: real_ibi_by_pid[participant]}, fs=30, win_len=128, block_minutes=3, stat="rmssd")[participant]
            # save rmssd real
            np.savez_compressed(f"rmssd_real_cv{self.cv_split}.npz", **rmssd_real_by_pid)
            # Dummy logvar dicts to satisfy the signature (same shapes per pid)
            zeros_like = lambda d: {pid: np.zeros_like(v, dtype=np.float32) for pid, v in d.items()}
            sdnn_logvar  = zeros_like(sdnn_pred_by_pid)
            rmssd_logvar = zeros_like(rmssd_pred_by_pid)
            # --- end for participant ---

        real_all = np.concatenate(list(real_hr_by_pid.values())) if real_hr_by_pid else np.array([])
        pred_all = np.concatenate(list(pred_hr_by_pid.values()))  if pred_hr_by_pid else np.array([])
        ppg_all  = np.concatenate(list(ppg_hr_by_pid.values()))   if ppg_hr_by_pid  else np.array([])

        real_ibi_all = np.concatenate(list(real_ibi_by_pid.values())) if real_ibi_by_pid else np.array([])
        pred_ibi_all = np.concatenate(list(pred_ibi_by_pid.values()))  if pred_ibi_by_pid else np.array([])
        ppg_ibi_all  = np.concatenate(list(ppg_ibi_by_pid.values()))   if ppg_ibi_by_pid  else np.array([])

        printing(real_all, pred_all, ppg_all, real_ibi_all, pred_ibi_all, ppg_ibi_all)
        #
        # ==========================
        # Uncertainty calibration + condition-wise error (window-level IBI)
        # ==========================
        OUT_DIR = os.path.join(self.log_testing_dir, f"cv{self.cv_split}", "uncertainty_eval")
        os.makedirs(OUT_DIR, exist_ok=True)

        BAD_ERR_MS = 50.0     # "failure" threshold for AUROC + gating analysis
        N_BINS = 12
        N_MOTION_BINS = 5

        def _finite(x):
            x = np.asarray(x).ravel()
            return x[np.isfinite(x)]

        def _imu_rms(imu_mat):
            x = np.asarray(imu_mat)
            return np.sqrt(np.mean(x**2, axis=1))  # [n_windows]

        def _bin_edges_quantile(x, n_bins):
            x = _finite(x)
            qs = np.linspace(0, 1, n_bins + 1)
            edges = np.quantile(x, qs)
            # enforce strict increase
            for i in range(1, len(edges)):
                if edges[i] <= edges[i-1]:
                    edges[i] = edges[i-1] + 1e-12
            return edges

        def _save(fig, name):
            fig.savefig(os.path.join(OUT_DIR, name + ".svg"), format="svg", bbox_inches="tight")
            fig.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=300, bbox_inches="tight")
            plt.close(fig)

        def _auc(scores, labels01):
            scores = np.asarray(scores).ravel()
            labels01 = np.asarray(labels01).ravel().astype(int)
            m = np.isfinite(scores) & np.isfinite(labels01)
            scores = scores[m]
            labels01 = labels01[m]
            n1 = np.sum(labels01 == 1)
            n0 = np.sum(labels01 == 0)
            if n1 == 0 or n0 == 0:
                return np.nan
            order = np.argsort(scores)
            ranks = np.empty_like(order, dtype=float)
            ranks[order] = np.arange(1, len(scores) + 1)
            # average ranks for ties
            s_sorted = scores[order]
            i = 0
            while i < len(scores):
                j = i
                while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
                    j += 1
                if j > i:
                    avg = (i + 1 + j + 1) / 2.0
                    ranks[order[i:j+1]] = avg
                i = j + 1
            sum_ranks_pos = np.sum(ranks[labels01 == 1])
            return float((sum_ranks_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))

        # ---- collect window-level arrays (aligned) ----
        E = []   # abs error (ms)
        S = []   # predicted sigma (ms)
        M = []   # motion rms
        PID = []

        for pid in pred_ibi_by_pid.keys():
            pred_ms = np.asarray(pred_ibi_by_pid[pid]).ravel()
            real_ms = np.asarray(real_ibi_by_pid[pid]).ravel()
            lv = np.asarray(pred_hr_logvar_by_pid[pid]).ravel()   # log-variance produced by model

            n = min(len(pred_ms), len(real_ms), len(lv))
            if n < 5:
                continue

            pred_ms = pred_ms[:n]
            real_ms = real_ms[:n]
            lv = lv[:n]

            abs_err = np.abs(pred_ms - real_ms)

            # uncertainty: sigma = exp(0.5 * logvar)
            sigma = np.exp(0.5 * lv).astype(np.float32)

            # IMPORTANT: your mu_s is in seconds and you convert to mu_ms.
            # If hr_logvar corresponds to variance of mu_s (seconds^2), sigma is in seconds -> convert:
            sigma_ms = sigma * 1000.0

            imu_mat = imu_win_by_pid.get(pid, None)
            if imu_mat is None:
                motion = np.full((n,), np.nan, dtype=np.float32)
            else:
                motion = _imu_rms(imu_mat)[:n].astype(np.float32)

            ok = np.isfinite(abs_err) & np.isfinite(sigma_ms)
            abs_err = abs_err[ok]
            sigma_ms = sigma_ms[ok]
            motion = motion[ok]

            E.append(abs_err.astype(np.float32))
            S.append(sigma_ms.astype(np.float32))
            M.append(motion.astype(np.float32))
            PID.append(np.full(abs_err.shape, pid, dtype=object))

        E = np.concatenate(E) if E else np.array([], dtype=np.float32)
        S = np.concatenate(S) if S else np.array([], dtype=np.float32)
        M = np.concatenate(M) if M else np.array([], dtype=np.float32)

        print("[uncertainty_eval] N windows:", E.size,
            "MAE(ms):", float(np.mean(E)) if E.size else None,
            "median sigma(ms):", float(np.median(S)) if S.size else None)

        # ---- 1) Coverage: does k*sigma contain |error|? ----
        ks = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        cov = np.array([np.mean(E <= (k * S)) for k in ks], dtype=np.float32) * 100.0

        fig, ax = plt.subplots(figsize=(3.25, 2.0), constrained_layout=True)
        ax.plot(ks, cov, marker="o")
        ax.set_xlabel("k in |error| ≤ k·σ")
        ax.set_ylabel("Coverage (%)")
        ax.set_title("Coverage under predicted uncertainty")
        _save(fig, "coverage_k_sigma")

        # ---- 2) Reliability: bin by sigma and compare mean sigma vs mean |error| ----
        edges = _bin_edges_quantile(S, N_BINS)
        mean_s, mean_e = [], []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i+1]
            idx = (S >= lo) & (S < hi)
            if np.sum(idx) < 20:
                continue
            mean_s.append(float(np.mean(S[idx])))
            mean_e.append(float(np.mean(E[idx])))

        fig, ax = plt.subplots(figsize=(3.25, 2.0), constrained_layout=True)
        ax.plot(mean_s, mean_e, marker="o")
        mx = max(np.max(mean_s) if len(mean_s) else 1, np.max(mean_e) if len(mean_e) else 1)
        ax.plot([0, mx], [0, mx], linestyle="--", linewidth=1)
        ax.set_xlabel("Mean predicted σ (ms)")
        ax.set_ylabel("Mean |error| (ms)")
        ax.set_title("Reliability: error vs σ (binned)")
        _save(fig, "reliability_error_vs_sigma")

        # ---- 3) Risk–coverage: drop high-uncertainty windows ----
        order = np.argsort(S)  # low sigma first
        E_sorted = E[order]

        cover = np.linspace(0.1, 1.0, 10)
        risk = []
        for c in cover:
            k = max(1, int(c * len(E_sorted)))
            risk.append(float(np.mean(E_sorted[:k])))

        fig, ax = plt.subplots(figsize=(3.25, 2.0), constrained_layout=True)
        ax.plot(cover * 100.0, risk, marker="o")
        ax.set_xlabel("Coverage kept (%) (lowest σ)")
        ax.set_ylabel("MAE on kept windows (ms)")
        ax.set_title("Risk–coverage (uncertainty gating)")
        _save(fig, "risk_coverage")

        # ---- 4) AUROC: does sigma detect failures? (error > BAD_ERR_MS) ----
        bad = (E > BAD_ERR_MS).astype(int)
        auc = _auc(S, bad)

        fig, ax = plt.subplots(figsize=(3.25, 1.4), constrained_layout=True)
        ax.axis("off")
        ax.text(0.02, 0.65, f"Failure threshold: |error| > {BAD_ERR_MS:.0f} ms", fontsize=9)
        ax.text(0.02, 0.30, f"AUROC(σ → failure): {auc:.3f}", fontsize=11)
        _save(fig, "auc_failure")

        print("[uncertainty_eval] AUROC:", auc)

        # ---- 5) Condition-wise: error vs motion intensity (quantile bins) ----
        okm = np.isfinite(M)
        if np.sum(okm) >= 50:
            M0 = M[okm]
            E0 = E[okm]
            S0 = S[okm]

            m_edges = _bin_edges_quantile(M0, N_MOTION_BINS)
            mae_bins, sig_bins, xlab = [], [], []
            for i in range(len(m_edges) - 1):
                lo, hi = m_edges[i], m_edges[i+1]
                idx = (M0 >= lo) & (M0 < hi)
                if np.sum(idx) < 20:
                    continue
                mae_bins.append(float(np.mean(E0[idx])))
                sig_bins.append(float(np.median(S0[idx])))
                xlab.append(str(i + 1))

            fig, ax = plt.subplots(figsize=(3.25, 2.0), constrained_layout=True)
            ax.plot(range(len(mae_bins)), mae_bins, marker="o", label="MAE (ms)")
            ax.set_xticks(range(len(xlab)))
            ax.set_xticklabels(xlab)
            ax.set_xlabel("Motion bin (low → high, quantiles)")
            ax.set_ylabel("MAE (ms)")
            ax.set_title("Condition-wise: error vs motion")

            ax2 = ax.twinx()
            ax2.plot(range(len(sig_bins)), sig_bins, marker="o", linestyle="--", label="Median σ (ms)")
            ax2.set_ylabel("Median σ (ms)")

            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper left")

            _save(fig, "error_vs_motion")
        else:
            print("[uncertainty_eval] motion missing or too few samples; skipping.")

        print("[uncertainty_eval] saved to:", OUT_DIR)
        #

        M = np.asarray(M).ravel()
        E = np.asarray(E).ravel()
        # If E > 1000, discard
        E = np.where(E > 1000.0, np.nan, E)
        ok = np.isfinite(M) & np.isfinite(E) & (M >= 0) & (E >= 0)
        M0, E0 = M[ok], E[ok]

        # cap to keep things fast
        cap = min(len(M0), 200000)
        M1, E1 = M0[:cap], E0[:cap]

        # ---- robust motion normalization ----
        # pick one:
        # 1) normalize by median (stable)
        scale = np.median(M1[M1 > 0]) if np.any(M1 > 0) else 1.0

        # 2) OR normalize by 95th percentile (puts most data in [0,~1])
        # scale = np.quantile(M1, 0.95) + 1e-12

        Mn = M1 / (scale + 1e-12)

        # ---- subsample scatter ----
        K = 25000
        rng = np.random.RandomState(0)
        if len(Mn) > K:
            idx = rng.choice(len(Mn), size=K, replace=False)
            Ms, Es = Mn[idx], E1[idx]
        else:
            Ms, Es = Mn, E1

        # ---- decile trend in log-space bins (works better with log-x plots) ----
        N_BINS = 10
        # logspace bins on normalized motion
        lo = max(np.min(Mn[Mn > 0]) if np.any(Mn > 0) else 1e-6, 1e-6)
        hi = np.quantile(Mn, 0.995) + 1e-12  # avoid extreme outliers
        edges = np.logspace(np.log10(lo), np.log10(hi), N_BINS + 1)

        centers, mean_err, nbin = [], [], []
        for i in range(N_BINS):
            a, b = edges[i], edges[i+1]
            m = (Mn >= a) & (Mn < b) if i < N_BINS-1 else (Mn >= a) & (Mn <= b)
            if m.sum() < 80:
                continue
            centers.append(float(np.sqrt(a*b)))            # geometric center
            mean_err.append(float(np.mean(E1[m])))
            nbin.append(int(m.sum()))

        # ---- plot ----
        fig, ax = plt.subplots(figsize=(3.25, 2.0), constrained_layout=True)
        ax.scatter(Ms, Es, s=3, alpha=0.20, label="windows")
        ax.plot(centers, mean_err, linewidth=2, marker="o", label="Mean error (log-bin trend)")

        ax.set_xscale("log")
        ax.set_xlabel("Motion magnitude (normalized, log scale)")
        ax.set_ylabel("|IBI error| (ms)")
        ax.set_title("Motion vs error")

        # # optional: annotate counts on trend points
        # for x, y, nn in zip(centers, mean_err, nbin):
        #     ax.text(x, y, f"n={nn}", fontsize=6, ha="center", va="bottom")

        ax.legend(frameon=False, fontsize=7, loc="upper left")

        fig.savefig(os.path.join(OUT_DIR, "motion_vs_error_logx.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(OUT_DIR, "motion_vs_error_logx.svg"), bbox_inches="tight")
        plt.show()


        # Evaluate HR
        # results = self.evaluate_predictions_2(
        #     pred_hr_by_pid, pred_hr_logvar_by_pid, real_hr_by_pid, ppg_hr_by_pid, self.config, self.log_testing_dir, self.cv_split,
        #     used_epoch, self.test_metrics, self.fig_all
        # )
        # Evaluate IBI
        # results = self.evaluate_predictions_2(
        #     pred_ibi_by_pid, pred_hr_logvar_by_pid, real_ibi_by_pid, ppg_ibi_by_pid, self.config, self.log_testing_dir, self.cv_split,
        #     used_epoch, self.test_metrics, self.fig_all
        # )

        # Evaluate SDNN
        # results = self.evaluate_predictions_2(
        #     sdnn_pred_by_pid, sdnn_logvar, sdnn_real_by_pid, sdnn_ppg_by_pid,
        #     self.config, self.log_testing_dir, self.cv_split, used_epoch, self.test_metrics, self.fig_all
        # )
        # Evaluate RMSSD
        # results = self.evaluate_predictions_2(
        #     rmssd_pred_by_pid, rmssd_logvar, rmssd_real_by_pid, rmssd_ppg_by_pid,
        #     self.config, self.log_testing_dir, self.cv_split, used_epoch, self.test_metrics, self.fig_all
        # )

        # Evaluate mean 60s IBI
        results = self.evaluate_predictions_2(
            mean60_pred_by_pid, sdnn_logvar, mean60_real_by_pid, mean60_ppg_by_pid,
            self.config, self.log_testing_dir, self.cv_split, used_epoch, self.test_metrics, self.fig_all
        )
        return results

### Helpers ###
import torch.nn as nn
def thaw_bn_all(module: nn.Module):
    """Make all BatchNorm1d layers trainable again (params + running stats)."""
    if isinstance(module, nn.BatchNorm1d):
        module.train()  # allow running_mean/var updates
        for p in module.parameters():
            p.requires_grad = True
        # Optional: if domains differ a lot, re-init running stats
        # module.reset_running_stats()

def freeze_all_params(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def enable_heads_and_last_decoder(model: nn.Module):
    """
    Unfreeze:
      - output heads: outcov, out_linear, ppg_proj, imu_enc, imu_proj, logvar_head
      - last decoder & skip path: cbr_up3 (and optionally cbr_up2), layer4
      - all BatchNorms (so BN stats adapt)
    """
    # 1) freeze everything
    freeze_all_params(model)
    # 2) thaw BNs globally so stats adapt to the new domain
    model.apply(thaw_bn_all)

    # 3) selectively unfreeze modules by name pattern
    train_keys = [
        "outcov", "out_linear",
        "ppg_proj", "imu_enc", "imu_proj", "logvar_head",
        "cbr_up3",                # last decoder block
        # "cbr_up2",              # <- uncomment if you want a bit more capacity
        "layer4",                 # deepest encoder block before decoder
    ]
    for name, p in model.named_parameters():
        if any(k in name for k in train_keys):
            p.requires_grad = True

def load_state_safely(model, ckpt_path, device='cuda'):
    """Loads a state_dict whether it was saved from DP (module.*) or not."""
    sd = torch.load(ckpt_path, map_location=device)
    if any(k.startswith('module.') for k in sd.keys()):
        # strip 'module.' for DataParallel
        sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model

def pids_from_loader(ld):
    s = set()
    for _, batch in enumerate(ld):
        for pid in batch[2]:
            s.add(pid)
    return sorted(s)

def ppg_window_to_spectrum(x: torch.Tensor, n_fft: int = 255) -> torch.Tensor:
    if not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")

    x = x.to(torch.float32)
    orig_dim = x.dim()

    if orig_dim == 1:               # [T] -> [1,1,T]
        x = x.unsqueeze(0).unsqueeze(0)
        squeeze_back = True
    elif orig_dim == 2:             # [B,T] -> [B,1,T]
        x = x.unsqueeze(1)
        squeeze_back = False
    elif orig_dim == 3:             # [B,1,T]
        squeeze_back = False
    else:
        raise ValueError(f"Expected [T], [B,T], or [B,1,T], got shape {tuple(x.shape)}")

    B, C, T = x.shape
    if C != 1:
        raise ValueError(f"Channel dim must be 1; got C={C}")

    w = torch.hann_window(T, periodic=True, device=x.device, dtype=x.dtype)  # [T]
    xw = x * w.view(1, 1, T)

    # RFFT over time dim with zero-padding to n_fft
    spec = torch.fft.rfft(xw, n=n_fft, dim=-1)       # [B,1,n_bins]
    mag  = torch.abs(spec)
    logm = torch.log1p(mag)                          # log-compressed
    # logm = mag

    # Restore expected shape
    if orig_dim == 1:
        return logm.squeeze(0).squeeze(0)            # [n_bins]
    elif orig_dim == 2:
        return logm.squeeze(1)                        # [B,n_bins]
    else:
        return logm                                   # [B,1,n_bins]

@torch.no_grad()
def dump_sequences(model, data_loader, device, save_dir, fs=30, use_labels=True, cv_split=None):
    # put everything under save_dir/<cv_split>/ if provided
    base_dir = os.path.join(save_dir, str(cv_split)) if cv_split is not None else save_dir
    os.makedirs(base_dir, exist_ok=True)

    # accumulate dict: pid -> {idx: tensor[T]}
    pred_dict = {}
    gt_dict   = {}
    imu_dict  = {}     # pid -> {idx: tensor[T] or [C,T]}
    ecg_ibi_dict = {}

    tbar = tqdm(data_loader, ncols=80)
    for _, batch in enumerate(tbar):
        x = batch[0][0].to(device)          # video
        x_imu = batch[0][1]                 # imu
        y_pred = model(x).cpu()             # [B, T] diff-PPG
        y_lab  = batch[1][0].cpu() if (use_labels and isinstance(batch[1], (list,tuple))) else (
                 batch[1].cpu() if use_labels else None)
        label_ecg = batch[1][1]    

        B = y_pred.size(0)
        for i in range(B):
            pid  = batch[2][i]
            idx  = int(batch[3][i])
            pred_dict.setdefault(pid, {})[idx] = y_pred[i]
            imu_dict.setdefault(pid,  {})[idx] = x_imu[i]
            ecg_ibi_dict.setdefault(pid, {})[idx] = label_ecg[i].float()
            if use_labels and y_lab is not None:
                gt_dict.setdefault(pid, {})[idx] = y_lab[i]

    sos = signal.butter(2, [0.5, 8], btype="bandpass", fs=fs, output="sos")

    def _bandpass_if_needed(x):
        # x: tensor or np, returns float32 np
        x_np = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        if x_np.ndim != 1:
            x_np = np.squeeze(x_np)
        if x_np.size < 32:
            return x_np.astype(np.float32, copy=False)
        y = signal.sosfiltfilt(sos, x_np.astype(np.float64))
        return y.astype(np.float32, copy=False)

    def stitch_and_integrate(clip_map):
        # sort & cat
        clips = [clip_map[k] for k in sorted(clip_map.keys())]
        diff = torch.cat(clips, dim=0)  # [T]
        diff = diff - diff.mean()       # BEFORE cumsum
        integ = diff.cumsum(dim=0)
        k = max(3, int(1.0*fs) | 1)                      # ~1 s MA, odd
        w = torch.ones(k) / k
        ma = torch.nn.functional.conv1d(integ.view(1,1,-1), w.view(1,1,-1), padding=k//2).view(-1)
        integ_hp = (integ - ma)
        integ_bp = _bandpass_if_needed(integ_hp)
        return diff.numpy(), integ_bp

    def stitch_imu(clip_map):
        # accepts clips of shape [T] or [C,T]; returns [T] (if C=1) or [C,T]
        clips = [clip_map[k] for k in sorted(clip_map.keys())]
        blocks = []
        for t in clips:
            if t.dim() == 1:              # [T] -> [1,T]
                t = t.view(1, -1)
            elif t.dim() == 2:
                pass                      # [C,T]
            else:
                raise ValueError("IMU clip must be [T] or [C,T]")
            blocks.append(t)
        imu_full = torch.cat(blocks, dim=1)    # concat along time
        return imu_full.squeeze(0).numpy() if imu_full.size(0) == 1 else imu_full.numpy()

    def stitch_ecg(clip_map):
        """Concatenate ECG labels per-clip in order (works for scalars or 1D vectors)."""
        clips = [clip_map[k] for k in sorted(clip_map.keys())]
        # convert each to 1D numpy and concat
        arrs = []
        for t in clips:
            t_np = t.detach().cpu().numpy()
            arrs.append(np.ravel(t_np))
        return np.concatenate(arrs, axis=0) if len(arrs) else np.array([], dtype=np.float32)

    for pid in pred_dict.keys():
        pred_diff, pred_ppg = stitch_and_integrate(pred_dict[pid])
        np.save(f"{base_dir}/{pid}_pred_ppg_diff.npy", pred_diff)
        np.save(f"{base_dir}/{pid}_pred_ppg.npy",      pred_ppg)

    # IMU (GT only; no integration)
    imu_seq = None
    if pid in imu_dict:
        imu_seq = stitch_imu(imu_dict[pid])      # [T], single-channel mag
        np.save(f"{base_dir}/{pid}_imu.npy", imu_seq)

    if pid in gt_dict:
        gt_diff, gt_ppg = stitch_and_integrate(gt_dict[pid])
        np.save(f"{base_dir}/{pid}_gt_ppg_diff.npy", gt_diff)
        np.save(f"{base_dir}/{pid}_gt_ppg.npy",      gt_ppg)
        ecg_vec = stitch_ecg(ecg_ibi_dict[pid]).astype(np.float32, copy=False)
        np.save(f"{base_dir}/{pid}_label_ecg.npy", ecg_vec)

class UNetPairsDataset(torch.utils.data.Dataset):
    def __init__(self, seq_dir, pids, win_len_samples=128, hop_samples=128,
                 fs_in=30, low_pass=0.7, high_pass=2.8, require_imu=True,
                 # --- aug knobs ---
                 aug_prob=0.5,         # probability to apply augmentations
                 noise_std=0.02,       # add N(0, noise_std) after scaling
                 scale_range=(0.9,1.1),# multiplicative scale on signals
                 max_shift=32,          # +/- samples to circularly shift
                 norm_imu=False):
        """
        Returns from __getitem__: (ppg_z [128], imu_z [128], mean_ibi_ms [scalar])
        """
        self.samples = []
        self.fs_in = fs_in
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.win = int(win_len_samples)
        self.hop = int(hop_samples)

        # aug params
        self.aug_prob   = float(aug_prob)
        self.noise_std  = float(noise_std)
        self.scale_lo   = float(scale_range[0])
        self.scale_hi   = float(scale_range[1])
        self.max_shift  = int(max_shift)
        self.norm_imu   = bool(norm_imu)

        for pid in pids:
            x_path   = f"{seq_dir}/{pid}_pred_ppg.npy"
            y_path   = f"{seq_dir}/{pid}_gt_ppg.npy"
            imu_path = f"{seq_dir}/{pid}_imu.npy"
            ecg_path = f"{seq_dir}/{pid}_label_ecg.npy"

            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                continue
            if require_imu and not os.path.exists(imu_path):
                continue

            x   = np.load(x_path).astype(np.float32)     # pred PPG
            y   = np.load(y_path).astype(np.float64)     # GT  PPG
            imu = np.load(imu_path).astype(np.float32) if os.path.exists(imu_path) else None
            ecg = np.load(ecg_path).astype(np.float32) 

            # align lengths
            L = min(len(x), len(y), len(imu)) if imu is not None else min(len(x), len(y))
            x, y = x[:L], y[:L]
            if imu is not None: imu = imu[:L]

            w_idx = 0
            for s in range(0, max(1, L - self.win + 1), self.hop):
                e = s + self.win
                if e > L: break
                xw   = x[s:e].copy()
                yw   = y[s:e].copy()
                imuw = imu[s:e].copy() if imu is not None else np.zeros_like(xw, dtype=np.float32)

                mean_ibi_ms = float(ecg[w_idx])

                # mean_ibi_ms = _mean_ibi_ms(yw, self.fs_in, self.low_pass, self.high_pass)

                # hr_label, _ = _calculate_peak_hr(labels, fs=fs, show_plots=False)
                # [b, a] = butter(4, [0.7 / self.fs_in * 2, 2.8 / self.fs_in * 2], btype='bandpass')  # 0.7, 2.8
                # yw = filtfilt(b, a, np.double(yw))
                # hr_label, _ = _calculate_peak_hr(yw, fs=self.fs_in, show_plots=False)
                # import pdb; pdb.set_trace()

                # mean_ibi_ms = _mean_ibi_ms(yw, self.fs_in, self.low_pass, self.high_pass)
                if not np.isfinite(mean_ibi_ms):
                    w_idx += 1
                    continue

                # store tensors (no z-norm yet; do it in __getitem__)
                self.samples.append((
                    torch.from_numpy(xw.astype(np.float32)),         # [128]
                    torch.from_numpy(imuw.astype(np.float32)),       # [128]
                    torch.tensor(mean_ibi_ms, dtype=torch.float32)   # []
                ))
                w_idx += 1

    def _augment(self, ppg: torch.Tensor, imu: torch.Tensor):
            """light, label-preserving augs; ppg/imu are [128] tensors"""
            if torch.rand(1).item() >= self.aug_prob:
                return ppg, imu

            # consistent time shift for ppg & imu
            if self.max_shift > 0:
                k = int(torch.randint(-self.max_shift, self.max_shift+1, (1,)).item())
                if k != 0:
                    ppg = torch.roll(ppg, k)
                    imu = torch.roll(imu, k)

            # multiplicative scale (independent per channel, same range)
            if self.scale_hi > 0:
                s_ppg = torch.empty(1).uniform_(self.scale_lo, self.scale_hi).item()
                s_imu = torch.empty(1).uniform_(self.scale_lo, self.scale_hi).item()
                ppg = ppg * s_ppg
                imu = imu * s_imu

            # small Gaussian noise
            if self.noise_std > 0:
                ppg = ppg + torch.randn_like(ppg) * self.noise_std
                imu = imu + torch.randn_like(imu) * self.noise_std

            return ppg, imu

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ppg, imu, ibi_ms = self.samples[i]
        ibi_s = ibi_ms / 1000.0
        # apply augment
        ppg, imu = self._augment(ppg.clone(), imu.clone())

        # z-norm separately 
        def zn(t):
            m = t.mean()
            s = t.std()
            if s < 1e-6: s = 1e-6
            return (t - m) / s

        ppg = zn(ppg)
        ppg = ppg_window_to_spectrum(ppg)
        imu = ppg_window_to_spectrum(imu)

        return ppg, imu, ibi_s        

def _mean_ibi_ms(ppg_win, fs, low_pass=0.7, high_pass=2.8):
    """invert -> 4th order bandpass -> min-max -> peaks -> mean IBI (ms)"""
    if len(ppg_win) < 3:
        return np.nan

    # invert
    p = np.max(ppg_win) - ppg_win

    # bandpass
    try:
        b, a = butter(4, [low_pass / fs * 2.0, high_pass / fs * 2.0], btype='bandpass')
        p = filtfilt(b, a, p.astype(np.float64))
    except Exception:
        return np.nan

    # min-max
    p = p - np.min(p)
    denom = np.max(p)
    if denom <= 1e-12:
        return np.nan
    p = p / denom

    # peaks
    try:
        _, info = nk.ppg_peaks(p, sampling_rate=fs, method="elgendi", show=False)
        peaks = info.get("PPG_Peaks", None)
        if peaks is None or len(peaks) < 2:
            return np.nan
    except Exception:
        return np.nan

    ibi = np.diff(peaks) / float(fs) * 1000.0
    return float(np.nanmean(ibi)) if ibi.size > 0 and np.isfinite(ibi).any() else np.nan

class DaliaPairsDataset(torch.utils.data.Dataset):
    """
    Yields: (ppg[T], imu[T], ibi_ms[])
    - Uses median IBI per window (ms)
    - Skips windows with empty IBI arrays
    - Z-normalizes PPG per-window (like your UNetPairsDataset)
    """
    def __init__(self, root_dir: str, z_norm_ppg: bool = True):
        super().__init__()
        self.files = sorted(glob.glob(os.path.join(root_dir, "seg_*.npz")))
        if not self.files:
            raise FileNotFoundError(f"No seg_*.npz in {root_dir}")

        # Collect (file_idx, win_idx) where IBI exists
        self.index = []
        for f_idx, fpath in enumerate(self.files):
            with np.load(fpath, allow_pickle=True, mmap_mode="r") as npz:
                ibi = npz["ibi_ecg_ms"]  # object array of length nW
                for k in range(len(ibi)):
                    rr = ibi[k]
                    if isinstance(rr, np.ndarray) and rr.size > 0:
                        self.index.append((f_idx, k))

        if not self.index:
            raise RuntimeError("No windows with non-empty IBI found.")

        self._handles = [None] * len(self.files)
        self.z_norm_ppg = z_norm_ppg

    def __len__(self):
        return len(self.index)

    def _open(self, f_idx):
        if self._handles[f_idx] is None:
            self._handles[f_idx] = np.load(self.files[f_idx], allow_pickle=True, mmap_mode="r")
        return self._handles[f_idx]

    def __getitem__(self, i):
        f_idx, k = self.index[i]
        npz = self._open(f_idx)

        ppg = np.array(npz["ppg"][k], dtype=np.float32)   # (T,)
        imu = np.array(npz["imu"][k], dtype=np.float32)   # (T,) magnitude
        rr  = npz["ibi_ecg_ms"][k]                        # np.ndarray of ms
        ibi_ms = float(np.median(rr.astype(np.float32)))
        ibi_s  = ibi_ms / 1000.0

        if self.z_norm_ppg:
            m, s = float(ppg.mean()), float(ppg.std())
            if s < 1e-6: s = 1e-6
            ppg = (ppg - m) / s
        
        ppg = ppg_window_to_spectrum(torch.from_numpy(ppg))
        imu = ppg_window_to_spectrum(torch.from_numpy(imu))
        # ppg = torch.from_numpy(ppg.astype(np.float32))
        # imu = torch.from_numpy(imu.astype(np.float32))

        return ppg, imu, torch.tensor(ibi_s, dtype=torch.float32)

def gaussian_nll(mu, logvar, target, var_reg=1e-4):
    nll = 0.5 * (torch.exp(-logvar) * (mu - target)**2 + logvar)
    return nll.mean() + var_reg * (logvar**2).mean()

# def gaussian_nll(mu, target, var_reg): # Ablation
#     # robust to outliers, directly optimizes the median
#     return (mu - target).abs().mean()

def _parse_cuda_device(dev_str):
    dev = torch.device(dev_str)
    if dev.type == 'cuda':
        return 'cuda', (dev.index if dev.index is not None else 0)
    return dev.type, None

def _get_lr(opt):
    return opt.param_groups[0]['lr']

def train_secondStage(model, train_ds, val_ds, epochs=50, lr=5e-4, device="cuda",
                      grad_clip=1.0, wd=1e-7, save_path="best_unet_ibi.pth",
                      sec_val=None,                       # <- optional extra val set (e.g., Dalia)
                      patience=None,                      # early-stop on main val MAE
                      workers=None, prefetch_factor=4, persistent=True,
                      use_amp=True, multi_gpu=False,
                      sched_patience=15, sched_factor=0.5, min_lr=1e-6):

    if workers is None:
        workers = max(2, (os.cpu_count() or 4) // 2)
    
    train_ld = torch.utils.data.DataLoader(
        train_ds, batch_size=128, shuffle=True, num_workers=workers,
        drop_last=True, pin_memory=True, persistent_workers=persistent,
        prefetch_factor=prefetch_factor
    )
    val_ld = torch.utils.data.DataLoader(
        val_ds, batch_size=128, shuffle=False, num_workers=max(1, workers//2),
        pin_memory=True, persistent_workers=persistent, prefetch_factor=prefetch_factor
    )
    # optional second validation loader (purely for logging MAE)
    sec_ld = None
    if sec_val is not None:
        sec_ld = torch.utils.data.DataLoader(
            sec_val, batch_size=128, shuffle=False, num_workers=max(1, workers//2),
            pin_memory=True, persistent_workers=persistent, prefetch_factor=prefetch_factor
        )

    torch.backends.cudnn.benchmark = True

    dev_type, primary_idx = _parse_cuda_device(device)
    primary = torch.device(f'cuda:{primary_idx}') if dev_type == 'cuda' else torch.device('cpu')

    model = model.to(primary)
    if multi_gpu and torch.cuda.device_count() > 1 and dev_type == 'cuda':
        all_ids = list(range(torch.cuda.device_count()))
        device_ids = [primary_idx] + [i for i in all_ids if i != primary_idx]
        model = torch.nn.DataParallel(model, device_ids=device_ids, output_device=primary_idx)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and dev_type=='cuda'))

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=sched_factor, patience=sched_patience,
        threshold=1e-6, min_lr=min_lr
    )

    best_val_mae, best_epoch, wait = float("inf"), -1, 0

    for ep in range(epochs):
        # -------- train --------
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        tr_logvar_stats = _new_stats()

        pbar = tqdm(train_ld, desc=f"train {ep+1}/{epochs}", leave=False, ncols=100)
        for ppg, imu, yb in pbar:
            ppg = ppg.to(primary, non_blocking=True)[:, None, :]
            imu = imu.to(primary, non_blocking=True)[:, None, :]
            yb  = yb.to(primary,  non_blocking=True).view(-1)

            with torch.amp.autocast('cuda', enabled=(use_amp and dev_type=='cuda')):
                mu, logvar = model(ppg, imu)              # logvar is already clamped in your model
                loss = gaussian_nll(mu, logvar, yb).mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(opt)
                clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()

            bs = yb.size(0)
            tr_loss_sum += loss.item() * bs
            tr_n        += bs

            # --- collect logvar stats on the fly ---
            _accum_stats(tr_logvar_stats, logvar, lo=-10.0, hi=5.0)

            pbar.set_postfix(nll=f"{(tr_loss_sum/max(1,tr_n)):.4f}",
                            lr=f"{_get_lr(opt):.2e}")

        # -------- main validation --------
        model.eval()
        val_loss_sum, val_mae_sum, val_n = 0.0, 0.0, 0
        val_logvar_stats = _new_stats()

        vbar = tqdm(val_ld, desc=f"valid {ep+1}/{epochs}", leave=False, ncols=100)
        with torch.no_grad():
            for ppg, imu, yb in vbar:
                ppg = ppg.to(primary, non_blocking=True)[:, None, :]
                imu = imu.to(primary, non_blocking=True)[:, None, :]
                yb  = yb.to(primary,  non_blocking=True).view(-1)

                with torch.amp.autocast('cuda', enabled=(use_amp and dev_type=='cuda')):
                    mu, logvar = model(ppg, imu)
                    nll = gaussian_nll(mu, logvar, yb).mean()

                val_loss_sum += nll.item() * yb.size(0)
                val_mae_sum += torch.abs(mu - yb).sum().item() * 1000.0  # seconds -> ms
                val_n        += yb.size(0)

                # --- collect logvar stats for val ---
                _accum_stats(val_logvar_stats, logvar, lo=-10.0, hi=5.0)

        tr_nll = tr_loss_sum / max(1, tr_n)
        va_nll = val_loss_sum / max(1, val_n)
        va_mae = val_mae_sum  / max(1, val_n)

        # -------- optional second validation (only MAE + logvar stats) --------
        sec_mae = None
        sec_logvar_readout = None
        if sec_ld is not None:
            sec_mae_sum, sec_n = 0.0, 0
            sec_logvar_stats = _new_stats()
            with torch.no_grad():
                for ppg, imu, yb in sec_ld:
                    ppg = ppg.to(primary, non_blocking=True)[:, None, :]
                    imu = imu.to(primary, non_blocking=True)[:, None, :]
                    yb  = yb.to(primary,  non_blocking=True).view(-1)
                    mu, logvar = model(ppg, imu)
                    sec_mae_sum += torch.abs(mu - yb).sum().item() * 1000.0  # seconds -> ms
                    sec_n       += yb.size(0)
                    _accum_stats(sec_logvar_stats, logvar, lo=-10.0, hi=5.0)
            sec_mae = sec_mae_sum / max(1, sec_n)
            sec_logvar_readout = _finalize_stats(sec_logvar_stats)

        # scheduler on main val MAE
        prev_lr = _get_lr(opt)
        scheduler.step(va_mae)
        new_lr = _get_lr(opt)
        lr_msg = f" (lr {prev_lr:.2e}->{new_lr:.2e})" if new_lr < prev_lr else f" (lr {new_lr:.2e})"

        # finalize stat summaries
        tr_log = _finalize_stats(tr_logvar_stats)
        va_log = _finalize_stats(val_logvar_stats)

        improved = va_mae < best_val_mae - 1e-6
        msg = (f"epoch {ep}: train NLL {tr_nll:.4f} | val NLL {va_nll:.4f} "
            f"| val MAE(ms) {va_mae:.2f}{' *BEST*' if improved else ''}{lr_msg}\n"
            f"   logvar[train]: mean {tr_log['mean']:.3f}±{tr_log['std']:.3f} "
            f"min {tr_log['min']:.3f} max {tr_log['max']:.3f} "
            f"saturations(lo/hi) {100*tr_log['sat_lo']:.1f}%/{100*tr_log['sat_hi']:.1f}%\n"
            f"   logvar[valid]: mean {va_log['mean']:.3f}±{va_log['std']:.3f} "
            f"min {va_log['min']:.3f} max {va_log['max']:.3f} "
            f"saturations(lo/hi) {100*va_log['sat_lo']:.1f}%/{100*va_log['sat_hi']:.1f}%")
        if sec_mae is not None:
            sv = sec_logvar_readout
            msg += (f"\n   second val MAE(ms) {sec_mae:.2f} | "
                    f"logvar[second]: mean {sv['mean']:.3f}±{sv['std']:.3f} "
                    f"min {sv['min']:.3f} max {sv['max']:.3f} "
                    f"sats {100*sv['sat_lo']:.1f}%/{100*sv['sat_hi']:.1f}%")
        print(msg)

        if improved:
            best_val_mae = va_mae
            best_epoch   = ep
            torch.save((model.module if isinstance(model, torch.nn.DataParallel) else model).state_dict(), save_path)
            wait = 0
        else:
            wait += 1
            if patience is not None and wait >= patience:
                print(f"Early stop (patience={patience}). Best epoch {best_epoch} | best val MAE {best_val_mae:.2f} ms")
                break

    # reload best (by main validation)
    state = torch.load(save_path, map_location=primary)
    (model.module if isinstance(model, torch.nn.DataParallel) else model).load_state_dict(state)
    print(f"Loaded best model from epoch {best_epoch} with val MAE {best_val_mae:.2f} ms -> {save_path}")
    return model if not isinstance(model, torch.nn.DataParallel) else model.module

## Metrics ## 
def printing(real_hr_all, pred_hr_all, ppg_hr_all,
             real_ibi_all, pred_ibi_all, ppg_ibi_all):
    # --- HR (BPM) metrics ---
    if real_hr_all.size and pred_hr_all.size:
        print("== Model vs Real (HR, BPM) ==")
        print(f"MAE  : {mae(real_hr_all, pred_hr_all):.3f} BPM")
        print(f"RMSE : {rmse(real_hr_all, pred_hr_all):.3f} BPM")
        print(f"MAPE : {mape(real_hr_all, pred_hr_all):.2f}%")
        print(f"Corr : {corr(real_hr_all, pred_hr_all):.3f}")

    if real_hr_all.size and ppg_hr_all.size:
        print("\n== PPG Peaks vs Real (HR, BPM) ==")
        print(f"MAE  : {mae(real_hr_all, ppg_hr_all):.3f} BPM")
        print(f"RMSE : {rmse(real_hr_all, ppg_hr_all):.3f} BPM")
        print(f"MAPE : {mape(real_hr_all, ppg_hr_all):.2f}%")
        print(f"Corr : {corr(real_hr_all, ppg_hr_all):.3f}")

    # --- IBI (ms) metrics ---
    if real_ibi_all.size and pred_ibi_all.size:
        print("\n== Model vs Real (IBI, ms) ==")
        print(f"MAE  : {mae(real_ibi_all, pred_ibi_all):.2f} ms")
        print(f"RMSE : {rmse(real_ibi_all, pred_ibi_all):.2f} ms")
        print(f"MAPE : {mape(real_ibi_all, pred_ibi_all):.2f}%")
        print(f"Corr : {corr(real_ibi_all, pred_ibi_all):.3f}")

    if real_ibi_all.size and ppg_ibi_all.size:
        print("\n== PPG Peaks vs Real (IBI, ms) ==")
        print(f"MAE  : {mae(real_ibi_all, ppg_ibi_all):.2f} ms")
        print(f"RMSE : {rmse(real_ibi_all, ppg_ibi_all):.2f} ms")
        print(f"MAPE : {mape(real_ibi_all, ppg_ibi_all):.2f}%")
        print(f"Corr : {corr(real_ibi_all, ppg_ibi_all):.3f}")

    return

def mae(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return np.mean(np.abs(y - yhat))

def rmse(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return np.sqrt(np.mean((y - yhat)**2))

def mape(y, yhat, eps=1e-8):
    y, yhat = np.asarray(y), np.asarray(yhat)
    mask = np.abs(y) > eps
    return np.mean(np.abs((yhat[mask] - y[mask]) / y[mask])) * 100.0

def corr(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    if len(y) < 2:
        return np.nan
    return float(np.corrcoef(y, yhat)[0, 1])

def _accum_stats(stats, t, lo=-10.0, hi=5.0):
    """Update running stats dict for a 1D tensor t (already on device)."""
    t = t.detach()
    stats["sum"]   += t.sum().item()
    stats["sumsq"] += (t*t).sum().item()
    stats["n"]     += t.numel()
    # min/max across the whole batch
    stats["min"] = min(stats["min"], float(t.min().item()))
    stats["max"] = max(stats["max"], float(t.max().item()))
    # saturation rates at the clip bounds
    stats["sat_hi"] += (t >= (hi - 1e-6)).float().sum().item()
    stats["sat_lo"] += (t <= (lo + 1e-6)).float().sum().item()

def _finalize_stats(stats):
    if stats["n"] == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"),
                "max": float("nan"), "sat_hi": float("nan"), "sat_lo": float("nan")}
    mean = stats["sum"] / stats["n"]
    var  = max(0.0, stats["sumsq"] / stats["n"] - mean*mean)
    std  = var**0.5
    return {
        "mean": mean,
        "std":  std,
        "min":  stats["min"],
        "max":  stats["max"],
        "sat_hi": stats["sat_hi"] / stats["n"],  # fraction at upper clamp
        "sat_lo": stats["sat_lo"] / stats["n"],  # fraction at lower clamp
    }

def _new_stats():
    return {"sum":0.0,"sumsq":0.0,"n":0,"min":float("inf"),"max":-float("inf"),
            "sat_hi":0.0,"sat_lo":0.0}

def _sdnn_ms_any(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=0)) if x.size >= 1 else 0.0  # single element -> 0

def _rmssd_ms_any(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size >= 2:
        d = np.diff(x)
        return float(np.sqrt(np.mean(d*d)))
    else:
        return 0.0  # <2 points -> 0


def _blocks_from_ibi_dict(ibi_by_pid: dict, *, fs=30, win_len=128,
                              block_minutes=3, stat="sdnn"):
    """
    Per-128-frame HRV with a ~3-min centered window.
    Edge windows use whatever samples are available (no NaNs).
    """
    sec_per_win = win_len / float(fs)                 # ~4.267 s
    W = max(1, int(round((block_minutes*60.0) / sec_per_win)))  # ~42 windows for 3 mins
    half = W // 2
    use_fn = _sdnn_ms_any if stat.lower() == "sdnn" else _rmssd_ms_any

    out = {}
    for pid, arr in ibi_by_pid.items():
        x = np.asarray(arr, np.float32)
        n = x.size
        if n == 0:
            out[pid] = np.array([], dtype=np.float32)
            continue

        y = np.empty((n,), dtype=np.float32)
        for i in range(n):
            # shrink window near edges instead of NaN
            s = max(0, i - half)
            e = min(n, i + (W - half))  # ensures roughly W length when possible
            y[i] = use_fn(x[s:e])
        out[pid] = y
    return out

def _rolling_mean_ibi_ms(ibi_by_pid: dict, *, fs=30, win_len=128, block_seconds=60):
    """
    For each pid, compute a centered rolling MEAN of IBI (ms) over ~block_seconds.
    Output has the same length as the per-128-sample IBI sequence (one value per window).
    Edges shrink the window instead of padding with NaNs.
    """
    sec_per_win = win_len / float(fs)                      # ~4.267 s
    W = max(1, int(round(block_seconds / sec_per_win)))    # ~14 windows for 60 s
    half = W // 2

    out = {}
    for pid, arr in ibi_by_pid.items():
        x = np.asarray(arr, np.float64)
        n = x.size
        if n == 0:
            out[pid] = np.array([], dtype=np.float32)
            continue

        y = np.empty(n, dtype=np.float32)
        for i in range(n):
            s = max(0, i - half)
            e = min(n, i + (W - half))     # keeps ~W when possible
            seg = x[s:e]
            seg = seg[np.isfinite(seg)]
            y[i] = float(seg.mean()) if seg.size > 0 else np.nan
        out[pid] = y
    return out
