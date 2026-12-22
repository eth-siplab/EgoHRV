# EgoHRV

## Release quick start

This release includes the research source and all five selected EgoHRV visual checkpoints. The portable inference tools are in `evaluation/`; the original training and proficiency pipelines are in `egoPPG/`, `TimeDomain/`, and `egoPPG-ProficiencyEstimation/`.

```bash
cd evaluation
python -m pip install -r requirements.txt
python preprocess_raw.py --raw-root /path/to/egoPPG-DB --output-dir /path/to/clips --participants 001
python inference.py --input-dir /path/to/clips --participant 001 --fold 0 --output predictions.csv
```

Preprocessing expects synchronized NumPy recordings, not raw VRS files: `<id>_et.npy` with shape `(N,240,640)` and `<id>_imu_right.npy` with shape `(N,6)` at 30 Hz. Optional ECG labels require `<id>_ecg_original_fps.npy` at 1024 Hz and `--with-ecg-labels`. For further input details see `evaluation/README.md`.

| Fold | Visual checkpoint epoch | Held-out participants |
| --- | ---: | --- |
| 0 | 52 | 001–005 |
| 1 | 72 | 006–010 |
| 2 | 69 | 011–015 |
| 3 | 54 | 016–020 |
| 4 | 62 | 021–025 |

The cross-domain checkpoint is shared across folds. A PulseFormer fold-0 checkpoint is also included as a baseline. Models use 128 frames at 30 Hz, resized to 48×128. `--fold` selects a visual checkpoint; use the held-out fold when evaluating a participant from egoPPG-DB.

The research training configurations below retain their historical paths and debug settings. They require configuration before running; see `RELEASE_NOTES.md`. This release does not claim a fresh end-to-end reproduction of the paper's training experiments.

Official implementation of **EgoHRV: Continuous Heart Rate Variability Estimation from Egocentric Systems for Autonomic Response and Skill Assessment**, accepted at ECCV 2026.

Berken Utku Demirel and Christian Holz  
Department of Computer Science, ETH Zurich

[[Project page](https://siplab.org/projects/EgoHRV)] [[Paper](https://siplab.org/projects/EgoHRV)]

## Overview

EgoHRV estimates heart rate (HR), inter-beat intervals (IBIs), and heart rate variability (HRV) from the inward-facing gaze cameras and inertial measurements already available on egocentric headsets. The method contains three main components:

1. a 3D visual backbone with a lightweight low-high decomposition module for recovering a cleaner blood-volume-pulse signal from eye video;
2. a cross-domain, uncertainty-aware IBI estimator pretrained from contact PPG, ECG, and IMU signals; and
3. **PhysFusion**, which combines physiological features and their uncertainty with TimeSformer video features for proficiency estimation.

EgoHRV operates on 128-frame windows (approximately 4.3 seconds at 30 Hz). On egoPPG-DB, it obtains a 4-second HR MAE of **12.72 bpm** and an IBI MAE of **105.91 ms**. Adding its uncertainty-aware HRV features to egocentric video improves overall EgoExo4D proficiency accuracy from **39.69% to 46.75%** (a 17.8% relative improvement).

## Repository structure

```text
.
├── egoPPG/                         # EgoHRV preprocessing, models, training, and evaluation
│   ├── configs/                    # Dataset preprocessing and experiment configurations
│   ├── evaluation/                 # HR, HRV, and waveform metrics
│   ├── ml/
│   │   ├── data_loader/
│   │   ├── loss/
│   │   ├── models/                 # 3D backbone and low-high decomposition
│   │   └── trainer/                # Training and cross-domain IBI estimation
│   └── preprocessing/
├── TimeDomain/                     # Beat detection and time-domain HRV evaluation
└── egoPPG-ProficiencyEstimation/   # TimeSformer and PhysFusion proficiency pipeline
    ├── configs/EgoExo4D/
    ├── timesformer/
    └── tools/
```

The repository includes pretrained weights but does not redistribute egoPPG-DB, EgoExo4D, or participant predictions. Obtain datasets from their official providers.

## Installation

The HR/HRV and proficiency pipelines currently use separate environments.

### HR and HRV estimation

```bash
cd egoPPG
conda env create -f environment.yml
conda activate egoPPG
```

### Proficiency estimation

```bash
cd egoPPG-ProficiencyEstimation
conda env create -f environment.yml
conda activate timesformer
python setup.py develop
```

The paper's HR/HRV experiments were run on an NVIDIA RTX 4090. The proficiency experiments use four GPUs by default; the GPU count, batch sizes, and number of data-loader workers can be overridden in the YAML file or on the command line.

## Data preparation

### egoPPG-DB

Set `original_data_path` and `preprocessed_data_path` in:

```text
egoPPG/configs/preprocessing/config_preprocessing_egohrv.yml
```

Then run the preprocessing command from `egoPPG/`:

```bash
python -m preprocessing.preprocessing_egohrv
```

The paper uses eye-camera video at 30 Hz, clips of 128 frames, spatial resolution `48 x 128`, temporal differencing, and the official five-fold egoPPG-DB splits.

### EgoExo4D

Download EgoExo4D using its official tooling and prepare `train.csv`, `val.csv`, and `test.csv` split files. Each line consumed by the TimeSformer loader has the form:

```text
/absolute/path/to/video.mp4 <proficiency_class_id>
```

Class IDs correspond to the four proficiency levels: novice, early expert, intermediate expert, and late expert. Point `DATA.PATH_TO_DATA_DIR` in the relevant file under `egoPPG-ProficiencyEstimation/configs/EgoExo4D/` to the directory containing the split files.

## Training and evaluation

Run all commands from the component directory shown below. Paths and devices in the supplied configurations are examples and must be changed for your machine.

### 1. Train and evaluate EgoHRV

In `egoPPG/configs/ml/egoppg_egoppg_PhysNetSA_hrv.yaml`, set:

- `TOOLBOX_MODE: "train_and_test"`;
- `TRAIN.EPOCHS: 100`;
- `DATA_PATH` and `FILE_PATH`;
- `DEVICE`; and
- the desired output and checkpoint paths under `LOG` and `MODEL`.

Then run:

```bash
cd egoPPG
python -m ml.main_ml \
  --cfg_path configs/ml/egoppg_egoppg_PhysNetSA_hrv.yaml
```

The visual backbone and low-high module use Adam with learning rate `9e-4` and batch size 4. Cross-domain IBI pretraining uses Adam with learning rate `5e-4`, weight decay `1e-7`, batch size 128, and 100 epochs. Checkpoints are selected using validation MAE.

For evaluation only, set `TOOLBOX_MODE: "only_test"` and provide `INFERENCE.MODEL_PATH`.

### 2. Extract physiological features for EgoExo4D

Use the frozen EgoHRV and cross-domain IBI checkpoints to produce one IBI mean and log-variance per 128-frame window. Store these arrays outside the Git repository and configure their location in the EgoExo4D data loader before proficiency training.

### 3. Train PhysFusion for proficiency estimation

The paper uses 16-frame TimeSformer clips sampled every 16 frames and trains for 15 epochs. For the egocentric HRV configuration:

```bash
cd egoPPG-ProficiencyEstimation
python tools/run_net.py \
  --cfg configs/EgoExo4D/TimeSformer_divST_16x16_448_ego_4gpus_egohrv.yaml \
  DATA.PATH_TO_DATA_DIR /path/to/egoexo4d/ego/splits \
  OUTPUT_DIR /path/to/output
```

Related configurations provide ego-only, exo-only, ego+exo, HR, HRV, and ablation variants. Set `NUM_GPUS`, `TRAIN.BATCH_SIZE`, `TEST.BATCH_SIZE`, and `DATA_LOADER.NUM_WORKERS` according to the available hardware.

## Main results

### HR and HRV on egoPPG-DB

| Metric | 4 s | 60 s |
| --- | ---: | ---: |
| HR MAE (bpm) | **12.72** | **7.13** |
| HR RMSE (bpm) | **18.27** | **10.76** |
| IBI MAE (ms) | **105.91** | **87.75** |
| IBI RMSE (ms) | **149.78** | **119.80** |

For time-domain HRV, EgoHRV obtains an SDNN MAE of **10.89 ms** and an RMSSD MAE of **19.14 ms**.

### Proficiency estimation on EgoExo4D

| Input | Baseline | + HR | + HRV (ours) |
| --- | ---: | ---: | ---: |
| Ego | 39.69 | 44.30 | **46.75** |
| Exo | 34.75 | 37.00 | **37.77** |
| Ego + Exo | 37.80 | 41.18 | **43.52** |

Values are top-1 accuracy (%) averaged over three random seeds. See the paper for per-activity results, uncertainty calibration, ablations, and frequency-domain HRV metrics.

## Citation

If this code is useful in your research, please cite:

```bibtex
@inproceedings{demirel2026egohrv,
  title     = {EgoHRV: Continuous Heart Rate Variability Estimation from
               Egocentric Systems for Autonomic Response and Skill Assessment},
  author    = {Demirel, Berken Utku and Holz, Christian},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Acknowledgements

The HR/HRV code builds on [egoPPG](https://github.com/eth-siplab/egoPPG) and the proficiency pipeline builds on [TimeSformer](https://github.com/facebookresearch/TimeSformer). We thank the authors and dataset contributors for releasing their work.

## License and intended use

The original EgoHRV code and weights are provided under the non-commercial research and educational terms in [LICENSE](LICENSE). Adapted components retain their original notices and applicable third-party terms, including the TimeSformer license in `egoPPG-ProficiencyEstimation/LICENSE`.

EgoHRV is research software. Its outputs are estimates derived from video and are not intended for clinical diagnosis, treatment, or safety-critical monitoring.
