"""Trainer for direct 4-second HR regression from compact eye patch signals."""

import os

import numpy as np
import torch
import torch.optim as optim
from scipy.stats import pearsonr
from tqdm import tqdm

from ml.models.PatchResNetHR import PatchResNetHR
from ml.trainer.BaseTrainer import BaseTrainer
from utils import get_task_chunk_list


class PatchResNetHRTrainer(BaseTrainer):
    def __init__(self, config, data_loader, trainer_params):
        super().__init__()
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.cv_split = trainer_params["cv_split"]
        self.model_dir = trainer_params["model_dir"]
        self.log_training_dir = trainer_params["log_training_dir"]
        self.log_testing_dir = trainer_params["log_testing_dir"]
        self.test_metrics = trainer_params["test_metrics"]
        self.target_signal = config.LABEL_SIGNALS[0]
        if self.target_signal not in ("ecg", "classhr"):
            raise ValueError("PatchResNetHR requires an 'ecg' mean-IBI or 'classhr' label")

        model_config = config.MODEL.PATCH_RESNET
        self.model_config = model_config
        self.model = PatchResNetHR(
            image_height=config.TRAIN.DATA.PREPROCESS.RESIZE.H,
            image_width=config.TRAIN.DATA.PREPROCESS.RESIZE.W,
            in_channels=len(config.TRAIN.DATA.PREPROCESS.DATA_TYPE),
            patch_size=model_config.PATCH_SIZE,
            hidden_channels=model_config.HIDDEN_CHANNELS,
            num_blocks=model_config.NUM_BLOCKS,
            kernel_size=model_config.KERNEL_SIZE,
            stride=model_config.STRIDE,
            groups=model_config.GROUPS,
            downsample_gap=model_config.DOWNSAMPLE_GAP,
            increase_filter_gap=model_config.INCREASE_FILTER_GAP,
            dropout=model_config.DROPOUT,
            temporal_difference=model_config.TEMPORAL_DIFFERENCE,
            min_hr=model_config.MIN_HR,
            max_hr=model_config.MAX_HR,
        ).to(self.device)

        if config.NUM_OF_GPU_TRAIN > 1:
            first_device = self.device.index or 0
            device_ids = list(range(first_device, first_device + config.NUM_OF_GPU_TRAIN))
            self.model = torch.nn.DataParallel(self.model, device_ids=device_ids)

        if config.TOOLBOX_MODE == "train_and_test":
            if config.TEST.USE_LAST_EPOCH:
                raise ValueError(
                    "PatchResNetHR early stopping requires "
                    "TEST.USE_LAST_EPOCH: False so validation runs every epoch"
                )
            if model_config.EARLY_STOPPING_PATIENCE < 1:
                raise ValueError("EARLY_STOPPING_PATIENCE must be at least 1")
            self.loss_model = torch.nn.SmoothL1Loss(beta=5.0)
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=config.TRAIN.LR, weight_decay=model_config.WEIGHT_DECAY
            )
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=config.TRAIN.LR,
                epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=len(data_loader["train"]),
            )
        elif config.TOOLBOX_MODE != "only_test":
            raise ValueError("PatchResNetHR trainer initialized in incorrect toolbox mode")

    def _target_hr(self, batch, device):
        """Convert the configured cached label to one BPM target per clip."""
        label = batch[1][0].to(device=device, dtype=torch.float32)
        label = label.reshape(label.shape[0], -1).mean(dim=1)
        if self.target_signal == "ecg":
            # preprocessing_egohrv stores mean inter-beat interval in ms.
            return 60000.0 / label.clamp_min(1.0)
        return label

    def train(self, data_loader):
        if data_loader.get("train") is None:
            raise ValueError("No data for train")

        mean_training_losses, mean_valid_losses, lrs = [], [], []
        epochs_without_improvement = 0
        for epoch in range(self.max_epoch_num):
            self.model.train()
            epoch_losses = []
            tbar = tqdm(data_loader["train"], ncols=80, desc=f"Train epoch {epoch}")
            for batch in tbar:
                video = batch[0][0].to(self.device, non_blocking=True)
                target = self._target_hr(batch, self.device)
                self.optimizer.zero_grad(set_to_none=True)
                prediction = self.model(video)
                loss = self.loss_model(prediction, target)
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                epoch_losses.append(loss.item())
                lrs.append(self.scheduler.get_last_lr()[0])
                tbar.set_postfix(loss=f"{loss.item():.3f}")

            mean_training_losses.append(float(np.mean(epoch_losses)))
            self.save_model(self.model_dir, self.model, self.cv_split, epoch)
            valid_loss = self.valid(data_loader)
            mean_valid_losses.append(valid_loss)
            improved = self.min_valid_loss is None or valid_loss < self.min_valid_loss
            if improved:
                self.min_valid_loss = valid_loss
                self.best_epoch = epoch
                epochs_without_improvement = 0
                print(f"Update best model: epoch {epoch}, validation loss {valid_loss:.4f}")
            else:
                epochs_without_improvement += 1

            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch}: train loss {mean_training_losses[-1]:.4f}, "
                f"validation loss {valid_loss:.4f}, learning rate {current_lr:.3e}, "
                f"epochs without improvement {epochs_without_improvement}/"
                f"{self.model_config.EARLY_STOPPING_PATIENCE}"
            )
            if epochs_without_improvement >= self.model_config.EARLY_STOPPING_PATIENCE:
                print(
                    f"Early stopping at epoch {epoch}: validation loss has not improved "
                    f"for {epochs_without_improvement} epochs. Best epoch was {self.best_epoch}."
                )
                break

        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(
                mean_training_losses,
                mean_valid_losses,
                lrs,
                self.config,
                self.log_training_dir,
                self.cv_split,
            )
        np.save(
            os.path.join(self.log_training_dir, f"cv{self.cv_split}_best_epoch.npy"),
            np.asarray(self.best_epoch),
        )

    def valid(self, data_loader):
        if data_loader.get("valid") is None:
            raise ValueError("No data for valid")
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in tqdm(data_loader["valid"], ncols=80, desc="Validation"):
                prediction = self.model(batch[0][0].to(self.device, non_blocking=True))
                target = self._target_hr(batch, self.device)
                losses.append(self.loss_model(prediction, target).item())
        return float(np.mean(losses))

    @staticmethod
    def _safe_pearson(target, prediction):
        if len(target) < 2 or np.std(target) == 0 or np.std(prediction) == 0:
            return np.nan
        return float(pearsonr(target, prediction)[0])

    def _evaluate_clips(self, records, used_epoch):
        tasks = self.config.TASKS_EVALUATE
        targets = {task: [] for task in tasks}
        predictions = {task: [] for task in tasks}
        for participant, chunk_index, prediction, target in records:
            targets["overall"].append(target)
            predictions["overall"].append(prediction)
            if self.config.TASKS_TO_USE:
                task_info = get_task_chunk_list(self.config, participant)
                task = task_info["task_names"][chunk_index]
                if task in targets:
                    targets[task].append(target)
                    predictions[task].append(prediction)

        metric_names = self.test_metrics[self.target_signal]
        results = {self.target_signal: {task: {} for task in tasks}}
        evaluation_path = os.path.join(self.log_testing_dir, f"cv{self.cv_split}_Evaluation.txt")
        with open(evaluation_path, "w") as output_file:
            output_file.write(f"Used Epoch: {used_epoch}\nWindow: one 128-frame clip\n")
            for task in tasks:
                target = np.asarray(targets[task], dtype=np.float64)
                prediction = np.asarray(predictions[task], dtype=np.float64)
                for metric in metric_names:
                    if target.size == 0:
                        value = np.nan
                    elif metric == "MAE":
                        value = float(np.mean(np.abs(prediction - target)))
                    elif metric == "RMSE":
                        value = float(np.sqrt(np.mean((prediction - target) ** 2)))
                    elif metric == "MAPE":
                        value = float(np.mean(np.abs((prediction - target) / target)) * 100.0)
                    elif metric == "Pearson":
                        value = self._safe_pearson(target, prediction)
                    else:
                        raise ValueError(f"Unsupported HR metric: {metric}")
                    results[self.target_signal][task][metric] = value
                output_file.write(
                    f"Task: {task}; N: {target.size}; "
                    + "; ".join(
                        f"{name}: {results[self.target_signal][task][name]:.4f}" for name in metric_names
                    )
                    + "\n"
                )
        return results

    def test(self, data_loader):
        if data_loader.get("test") is None:
            raise ValueError("No data for test")
        model_path, used_epoch = self.get_model_path(
            self.config,
            self.model_dir,
            self.log_training_dir,
            self.cv_split,
            self.max_epoch_num,
            self.best_epoch,
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        records = []
        with torch.no_grad():
            for batch in tqdm(data_loader["test"], ncols=80, desc="Testing"):
                prediction = self.model(batch[0][0].to(self.device, non_blocking=True)).cpu().numpy()
                target = self._target_hr(batch, torch.device("cpu")).numpy()
                for index in range(len(prediction)):
                    records.append(
                        (batch[2][index], int(batch[3][index]), float(prediction[index]), float(target[index]))
                    )
        return self._evaluate_clips(records, used_epoch)

    # main_ml historically calls test_hrv for every architecture.  This model
    # directly predicts window HR, so HR evaluation is the complete test path.
    def test_hrv(self, data_loader):
        return self.test(data_loader)
