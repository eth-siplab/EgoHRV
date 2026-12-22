"""Trainer for DeepPhys."""
import math
import os
import numpy as np
import torch
import torch.optim as optim

from ml.loss.PhysFormerLossComputer import TorchLossComputer
from ml.loss.PhysNetNegPearsonLoss import Neg_Pearson
from ml.models.PhysFormer import ViT_ST_ST_Compact3_TDC_gra_sharp
from ml.trainer.BaseTrainer import BaseTrainer
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader, Subset, random_split

from scipy import signal
from scipy.signal import butter, filtfilt, detrend, welch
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

class PhysFormerTrainer(BaseTrainer):
    def __init__(self, config, data_loader, trainer_params):
        """Inits parameters from args and the writer for TensorboardX."""
        super().__init__()
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.cv_split = trainer_params['cv_split']
        self.spec_all = trainer_params['spec_all']
        self.fig_all = trainer_params['fig_all']
        self.model_dir = trainer_params['model_dir']
        self.log_training_dir = trainer_params['log_training_dir']
        self.log_testing_dir = trainer_params['log_testing_dir']
        self.test_metrics = trainer_params['test_metrics']
        self.no_labels = config.INFERENCE.NO_LABELS

        # PhysFormer specific
        self.chunk_len = config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH
        self.dropout_rate = config.MODEL.DROP_RATE
        self.patch_size = config.MODEL.PHYSFORMER.PATCH_SIZE
        self.dim = config.MODEL.PHYSFORMER.DIM
        self.ff_dim = config.MODEL.PHYSFORMER.FF_DIM
        self.num_heads = config.MODEL.PHYSFORMER.NUM_HEADS
        self.num_layers = config.MODEL.PHYSFORMER.NUM_LAYERS
        self.theta = config.MODEL.PHYSFORMER.THETA
        self.frame_rate = config.TRAIN.DATA.FS
        self.no_labels = config.INFERENCE.NO_LABELS
        if config.LABEL_SIGNALS[0] == 'rr':
            self.min_hr_rr = 8
            self.max_hr_rr = 36
        else:
            self.min_hr_rr = 30
            self.max_hr_rr = 180

        device_ids_list = list(range(int(config.DEVICE[-1]), int(config.DEVICE[-1]) + config.NUM_OF_GPU_TRAIN))
        self.model = ViT_ST_ST_Compact3_TDC_gra_sharp(
            image_size=(self.chunk_len, config.TRAIN.DATA.PREPROCESS.RESIZE.H, config.TRAIN.DATA.PREPROCESS.RESIZE.W),
            patches=(self.patch_size,) * 3, dim=self.dim, ff_dim=self.ff_dim, num_heads=self.num_heads,
            num_layers=self.num_layers, dropout_rate=self.dropout_rate, theta=self.theta).to(self.device)
        if len(device_ids_list) > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=device_ids_list)

        if config.TOOLBOX_MODE == "train_and_test":
            self.criterion_reg = torch.nn.MSELoss()
            self.criterion_L1loss = torch.nn.L1Loss()
            self.criterion_class = torch.nn.CrossEntropyLoss()
            # self.criterion_Pearson = torch.nn.MSELoss()  # obtained better results with this
            self.criterion_Pearson = Neg_Pearson()
            self.optimizer = optim.Adam(self.model.parameters(), lr=config.TRAIN.LR)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=len(data_loader["train"]))
        elif config.TOOLBOX_MODE == "only_test":
            pass
        else:
            raise ValueError("PhysNet trainer initialized in incorrect toolbox mode!")
        
    # HR calculation based on ground truth label
    def get_hr_rr(self, y, fs):
        p, q = welch(y, fs, nfft=1e5/fs, nperseg=np.min((len(y)-1, 256)))
        return p[(p > self.min_hr_rr/60) & (p < self.max_hr_rr/60)][np.argmax(q[(p > self.min_hr_rr/60) & (p < self.max_hr_rr/60)])] * 60

    def train(self, data_loader):
        """Training routine for model"""
        if data_loader["train"] is None:
            raise ValueError("No data for train")

        a_start = 1.0
        b_start = 1.0
        exp_a = 0.5  # Unused
        exp_b = 1.0

        mean_training_losses = []
        mean_valid_losses = []
        lrs = []
        for epoch in range(self.max_epoch_num):
            print('')
            print(f"====Training Epoch: {epoch}====")
            running_loss = 0.0
            train_loss = []

            loss_rPPG_avg = []
            loss_peak_avg = []
            loss_kl_avg_test = []
            loss_hr_mae = []

            self.model.train()
            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                hr = torch.tensor([self.get_hr_rr(i, self.config.TRAIN.DATA.FS)
                                   for i in batch[1][0]]).float().to(self.device)
                data = batch[0][0].to(self.device)
                label = batch[1][0].to(self.device)

                self.optimizer.zero_grad()  # reset gradients

                gra_sharp = 2.0
                pred, _, _, _ = self.model(data, gra_sharp)

                if self.config.LABEL_SIGNALS[0] != 'hr':
                    label = (label - torch.mean(label)) / torch.std(label)  # normalize
                    pred = (pred - torch.mean(pred)) / torch.std(pred)  # normalize

                loss_rPPG = self.criterion_Pearson(pred, label)

                fre_loss = 0.0
                kl_loss = 0.0
                train_mae = 0.0
                for bb in range(data.shape[0]):
                    loss_distribution_kl, fre_loss_temp, train_mae_temp = (
                        TorchLossComputer.cross_entropy_power_spectrum_DLDL_softmax2(pred[bb], hr[bb], self.frame_rate,
                                                                                     1.0, self.device, self.min_hr_rr,
                                                                                     self.max_hr_rr))
                    fre_loss = fre_loss+fre_loss_temp
                    kl_loss = kl_loss+loss_distribution_kl
                    train_mae = train_mae+train_mae_temp
                fre_loss /= data.shape[0]
                kl_loss /= data.shape[0]
                train_mae /= data.shape[0]

                if epoch > 10:
                    a = 0.05
                    b = 5.0
                else:
                    a = a_start
                    b = b_start * math.pow(exp_b, epoch/10.0)

                loss = a*loss_rPPG + b*(fre_loss+kl_loss)
                loss.backward()
                self.optimizer.step()
                tbar.set_postfix(loss=loss.item())

                loss_rPPG_avg.append(float(loss_rPPG.data))
                loss_peak_avg.append(float(fre_loss.data))
                loss_kl_avg_test.append(float(kl_loss.data))
                loss_hr_mae.append(float(train_mae))

                running_loss += loss.item()
                if idx % 50 == 49:  # print every 100 mini-batches
                    print(f'\nepoch:{epoch}, batch:{idx + 1}, '
                        f'lr:0.0001, sharp:{gra_sharp:.3f}, a:{a:.3f}, NegPearson:{np.mean(loss_rPPG_avg[-2000:]):.4f}, '
                        f'\nb:{b:.3f}, kl:{np.mean(loss_kl_avg_test[-2000:]):.3f}, fre_CEloss:{np.mean(loss_peak_avg[-2000:]):.3f}, '
                        f'hr_mae:{np.mean(loss_hr_mae[-2000:]):.3f}')
                train_loss.append(loss.item())

            lrs.append(self.scheduler.get_last_lr())
            self.scheduler.step()

            # Append mean training loss and save model of current epoch
            mean_training_losses.append(np.mean(loss_rPPG_avg))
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
            if self.config.LABEL_SIGNALS[self.config.LABEL_VALID] in ['ppg_finger', 'ppg_ear', 'ppg_nose', 'hr', 'rr',
                                                                      'ppg']:
                hrs = []
                vbar = tqdm(data_loader["valid"], ncols=80)
                for idx, batch in enumerate(vbar):
                    vbar.set_description("Validation")
                    data = batch[0][0].to(self.device)
                    label = batch[1][0].to(self.device)
                    gra_sharp = 2.0
                    pred, _, _, _ = self.model(data, gra_sharp)
                    if self.config.LABEL_SIGNALS[0] != 'hr':
                        label = (label - torch.mean(label)) / torch.std(label)  # normalize
                        pred = (pred - torch.mean(pred)) / torch.std(pred)  # normalize
                    for _1, _2 in zip(pred, label):
                        hrs.append((self.get_hr_rr(_1.cpu().detach().numpy(), self.config.TRAIN.DATA.FS),
                                    self.get_hr_rr(_2.cpu().detach().numpy(), self.config.TRAIN.DATA.FS)))
                RMSE = np.mean([(i - j) ** 2 for i, j in hrs]) ** 0.5
            else:
                raise ValueError("Label signal error! Please check label signal.")

        return RMSE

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
            for _, batch in enumerate(tqdm(data_loader["test"], ncols=80)):
                batch_size = batch[0][0].shape[0]
                data = batch[0][0].to(self.config.DEVICE)
                gra_sharp = 2.0
                pred, _, _, _ = self.model(data, gra_sharp)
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
            
            secondModel = UNET_1D_simp(input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1).cuda(self.config.DEVICE)
            # secondModel = UNET_1D_simp_noimu(input_dim=1, output_dim=128, layer_n=32, kernel_size=3, depth=1).cuda(self.config.DEVICE)
            # print parameter size
            print('Second stage model parameters:', sum(p.numel() for p in secondModel.parameters() if p.requires_grad))

            if os.path.isfile("best_unet_ibi2.pth"):
                print(f"[UNet-IBI] Loading pretrained checkpoint")
                secondModel = load_state_safely(secondModel, "best_unet_ibi2.pth", device=self.config.DEVICE)
                secondModel.eval()
                trained_model = secondModel
            else:
                # only initialize bias when training from scratch
                raise ValueError("[UNet-IBI] No pretrained checkpoint found!")

            with torch.no_grad():
                tbar = tqdm(data_loader["test"], ncols=80)
                for _, batch in enumerate(tbar):
                    batch_size = batch[0][0].shape[0]
                    gra_sharp = 2.0
                    pred, _, _, _ = self.model(batch[0][0].to(self.config.DEVICE), gra_sharp)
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
            import pdb; pdb.set_trace()
            #
            from pathlib import Path
            import pickle, gzip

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

            predictions_plain = to_plain(predictions)

            with gzip.open(base / "physformer_predictions_raw.pkl.gz", "wb") as f:
                pickle.dump(predictions_plain, f, protocol=4)
            #
            import pdb; pdb.set_trace()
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

                # --- collect ---
                pred_hr_by_pid[participant] = hr_pred_vec.astype(np.float32)
                real_hr_by_pid[participant] = real_hr_vec.astype(np.float32)
                ppg_hr_by_pid[participant]  = hr_pred_ppg_vec.astype(np.float32)

                pred_ibi_by_pid[participant] = mu_ms.astype(np.float32)     
                pred_hr_logvar_by_pid[participant] = hr_logvar.astype(np.float32)   
                real_ibi_by_pid[participant] = real_ibi_vec.astype(np.float32)   
                ppg_ibi_by_pid[participant]  = ppg_ibi_vec.astype(np.float32)   
                # Rolling mean 60s IBI 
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
            # results = self.evaluate_predictions_2(
            #     pred_hr_by_pid, pred_hr_logvar_by_pid, real_hr_by_pid, ppg_hr_by_pid, self.config, self.log_testing_dir, self.cv_split,
            #     used_epoch, self.test_metrics, self.fig_all
            # )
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

