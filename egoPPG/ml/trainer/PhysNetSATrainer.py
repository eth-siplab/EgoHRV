"""Trainer for DeepPhys."""
import os
import numpy as np
import torch
import torch.optim as optim

from ml.models.PhysNetSA import PhysNetSA
from ml.trainer.BaseTrainer import BaseTrainer
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from tqdm import tqdm

from scipy import signal
from scipy.signal import butter, filtfilt, detrend
from evaluation.post_process import _calculate_peak_hr
from .PhysNetSA_hrv_Trainer import train_secondStage, dump_sequences, pids_from_loader, _blocks_from_ibi_dict, _rolling_mean_ibi_ms   
from .PhysNetSA_hrv_Trainer import DaliaPairsDataset, UNetPairsDataset, UNET_1D_simp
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

class PhysNetSATrainer(BaseTrainer):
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
        self.model = PhysNetSA(frames=config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH, in_channels=1).to(self.device)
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
            train_loss = []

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
                if idx % 50 == 49:  # print every 50 mini-batches
                    print(f'[{epoch}, {idx + 1:5d}] loss: {running_loss / 50:.3f}')
                    running_loss = 0.0
                train_loss.append(loss.item())

                # Adjust optimizer and learning rate
                lrs.append(self.scheduler.get_last_lr())
                loss.backward()  # compute gradients
                self.optimizer.step()  # tell optimizer the gradients
                self.optimizer.zero_grad()  # reset gradients
                self.scheduler.step()
                tbar.set_postfix(loss=loss.item())

            # Append mean training loss and save model of current epoch
            mean_training_losses.append(np.mean(train_loss))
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
        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(mean_training_losses, mean_valid_losses, lrs, self.config, self.log_training_dir,
                                     self.cv_split)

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
        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()
        with torch.no_grad():
            tbar = tqdm(data_loader["test"], ncols=80)
            for _, batch in enumerate(tbar):
                batch_size = batch[0][0].shape[0]
                pred = self.model(batch[0][0].to(self.config.DEVICE))

                if self.no_labels:
                    label = pred
                else:
                    label = batch[1][0].to(self.config.DEVICE)

                for idx in range(batch_size):
                    subj_index = batch[2][idx]
                    sort_index = int(batch[3][idx])
                    if subj_index not in predictions[self.config.LABEL_SIGNALS[0]].keys():
                        for label_signal in self.config.LABEL_SIGNALS:
                            predictions[label_signal][subj_index] = dict()
                            labels[label_signal][subj_index] = dict()
                    predictions[self.config.LABEL_SIGNALS[0]][subj_index][sort_index] = pred[idx]
                    labels[self.config.LABEL_SIGNALS[0]][subj_index][sort_index] = label[idx]

        # Evaluate predicted outputs
        results = self.evaluate_predictions(predictions, labels, self.config, self.log_testing_dir, self.cv_split,
                                            used_epoch, self.test_metrics, self.fig_all, self.spec_all)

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

        if os.path.isfile("best_unet_ibi.pth"):
            print(f"[UNet-IBI] Loading pretrained checkpoint")
            secondModel = load_state_safely(secondModel, "best_unet_ibi.pth", device=self.config.DEVICE)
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
        imu = labels['imu'] if ('imu' in labels) else None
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
        # #
        # from pathlib import Path
        # import pickle, gzip

        # # tiny converter: tensors -> CPU numpy; recurse through dict/list/tuple
        # try:
        #     def to_plain(x):
        #         if isinstance(x, torch.Tensor): return x.detach().cpu().numpy()  # use .tolist() if you want pure Python
        #         if isinstance(x, dict):  return {k: to_plain(v) for k, v in x.items()}
        #         if isinstance(x, list):  return [to_plain(v) for v in x]
        #         if isinstance(x, tuple): return tuple(to_plain(v) for v in x)
        #         return x
        # except Exception:
        #     def to_plain(x):
        #         if isinstance(x, dict):  return {k: to_plain(v) for k, v in x.items()}
        #         if isinstance(x, list):  return [to_plain(v) for v in x]
        #         if isinstance(x, tuple): return tuple(to_plain(v) for v in x)
        #         return x

        # base = Path("data")
        # base.mkdir(parents=True, exist_ok=True)

        # predictions_plain = to_plain(predictions)

        # with gzip.open(base / "withoutlow_high_predictions_raw.pkl.gz", "wb") as f:
        #     pickle.dump(predictions_plain, f, protocol=4)
        # #
        # import pdb; pdb.set_trace()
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

            # align IBI to windows (1 IBI per window)
            if ibi_seq is None:
                real_ibi_vec = np.zeros((n_full,), dtype=np.float32)
                real_hr_vec  = np.zeros((n_full,), dtype=np.float32)
            else:
                real_ibi_vec = np.asarray(ibi_seq[:n_full], dtype=np.float32)
                real_hr_vec = 60000.0 / real_ibi_vec  # BPM

            # --- model batch ---
            pred_np = np.ascontiguousarray(pred_mat, dtype=np.float32)

            pred_t = torch.from_numpy(pred_np).to(self.config.DEVICE).unsqueeze(1)   

            with torch.no_grad():
                pred_t = ppg_window_to_spectrum(pred_t)
                imu_t  = ppg_window_to_spectrum(pred_t)
                mu_s, hr_logvar = trained_model(pred_t, imu_t)                 # expect [B] or [B,1]
            # convert for reporting
            mu_s = mu_s.detach().float().view(-1).cpu().numpy()          # seconds
            mu_ms = mu_s * 1000.0                                        # milliseconds
            hr_logvar = hr_logvar.detach().float().view(-1).cpu().numpy()
            hr_pred_vec = 60000.0 / mu_ms
            import pdb; pdb.set_trace()
            # --- collect ---
            pred_hr_by_pid[participant] = hr_pred_vec.astype(np.float32)
            real_hr_by_pid[participant] = real_hr_vec.astype(np.float32)
            ppg_hr_by_pid[participant]  = hr_pred_ppg_vec.astype(np.float32)

            pred_ibi_by_pid[participant] = mu_ms.astype(np.float32)     
            pred_hr_logvar_by_pid[participant] = hr_logvar.astype(np.float32)   
            real_ibi_by_pid[participant] = real_ibi_vec.astype(np.float32)   
            ppg_ibi_by_pid[participant]  = ppg_ibi_vec.astype(np.float32) 
            #
            mean60_pred_by_pid = _rolling_mean_ibi_ms(pred_ibi_by_pid, fs=30, win_len=128, block_seconds=60)
            mean60_real_by_pid = _rolling_mean_ibi_ms(real_ibi_by_pid, fs=30, win_len=128, block_seconds=60)
            mean60_ppg_by_pid  = _rolling_mean_ibi_ms(ppg_ibi_by_pid,  fs=30, win_len=128, block_seconds=60)
            # Build 3-min HRV blocks from 4.27s-window IBIs
            sdnn_pred_by_pid  = _blocks_from_ibi_dict(pred_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn")
            sdnn_real_by_pid  = _blocks_from_ibi_dict(real_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn")
            sdnn_ppg_by_pid   = _blocks_from_ibi_dict(ppg_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="sdnn") 

            rmssd_ppg_by_pid  = _blocks_from_ibi_dict(ppg_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="rmssd")
            rmssd_pred_by_pid = _blocks_from_ibi_dict(pred_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="rmssd")
            rmssd_real_by_pid = _blocks_from_ibi_dict(real_ibi_by_pid, fs=30, win_len=128, block_minutes=3, stat="rmssd")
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
        # import pdb; pdb.set_trace()
        # Evaluate HR
        results = self.evaluate_predictions_2(
            pred_hr_by_pid, pred_hr_logvar_by_pid, real_hr_by_pid, ppg_hr_by_pid, self.config, self.log_testing_dir, self.cv_split,
            used_epoch, self.test_metrics, self.fig_all
        )
        # Evaluate IBI
        # results = self.evaluate_predictions_2(
        #     pred_ibi_by_pid, pred_hr_logvar_by_pid, real_ibi_by_pid, ppg_ibi_by_pid, self.config, self.log_testing_dir, self.cv_split,
        #     used_epoch, self.test_metrics, self.fig_all
        # )
        #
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
        #
        # results = self.evaluate_predictions_2(
        #     mean60_pred_by_pid, sdnn_logvar, mean60_real_by_pid, mean60_ppg_by_pid,
        #     self.config, self.log_testing_dir, self.cv_split, used_epoch, self.test_metrics, self.fig_all
        # )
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