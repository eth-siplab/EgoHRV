# Release contents and reproducibility

Prepared from the existing research workspace on 2026-12-22. Source files were copied into this independent release directory; experiments, datasets, caches, IDE settings, unrelated foundation-model research, and generated build files were excluded.

## Included

- Five EgoHRV visual checkpoints selected by the saved validation best-epoch records for seed 0: epochs 52, 72, 69, 54, and 62.
- Cross-domain IBI checkpoint copied from `real_best_unet_ibi.pth`.
- PulseFormer seed-0 fold-0 baseline checkpoint, epoch 27.
- Portable preprocessing and inference scripts from the previously prepared evaluation package; EgoHRV inference now accepts `--fold`.
- Original HR/HRV model, training, loss, data loading, preprocessing, and metric code.
- TimeDomain evaluation source and TimeSformer proficiency source, configurations, and upstream notices.
- A manifest of SHA-256 hashes for all release files.

## Historical source limitations

The original research scripts are preserved for reference and further experiments. Configurations contain server-specific paths, devices, and debug settings. The preprocessing source contains interactive debugger stops; use `evaluation/preprocess_raw.py` for the portable inference path. Historical HRV trainers may write predictions, start cross-domain training, or require training/validation data even during testing. Use `evaluation/inference.py` for pretrained inference.

Proficiency training requires EgoExo4D downloads and annotations, split manifests, and extracted physiological features. Paths embedded in its loader and metrics need adapting. No trained proficiency checkpoint is included. Contact-data pretraining code is in the HRV trainer; its contact datasets and cached windows are not redistributed.

The short fold-0 evaluation previously measured IBI MAE 32.28 ms and HR MAE 3.25 bpm on 64 windows from participant 001. These are sanity-check results, not the aggregate paper metrics. Checkpoint compatibility is verified separately for all included EgoHRV folds.

## GitHub upload

Use this directory as the repository root. Commit the source, documentation, configuration files, license notices, and `SHA256SUMS`. The supplied `.gitignore` excludes model weights: attach `evaluation/weights/` as a release download, or explicitly manage these files with Git LFS. The delivery ZIP includes the weights for convenience. Do not upload the parent research workspace.
