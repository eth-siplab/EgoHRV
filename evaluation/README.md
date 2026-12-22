# Pretrained evaluation

Run commands from this directory. Install `requirements.txt` in a separate Python environment.

```bash
python preprocess_raw.py --raw-root /path/to/raw --output-dir /path/to/clips --participants 001
python inference.py --input-dir /path/to/clips --participant 001 --fold 0 --output predictions.csv
```

Synchronized raw participant folders must contain `<id>_et.npy` shaped `(N,240,640)` and `<id>_imu_right.npy` shaped `(N,6)` at 30 Hz. The preprocessing tool resizes side-by-side eye images to 48×128, applies the original task-level difference standardization, and writes 128-frame clips. It does not decode or synchronize VRS recordings. Add `--with-ecg-labels` to create optional reference labels from `<id>_ecg_original_fps.npy` at 1024 Hz.

Prepared inputs are `<id>_input_et<index>.npy` shaped `(1,128,48,128)`, matching `<id>_input_imu_right<index>.npy` shaped `(128,)`, and optional scalar `<id>_label_ecg<index>.npy` in milliseconds. Inference writes IBI, HR, and log-variance; when references exist it reports errors. Log-variance is for the IBI output in seconds squared.

Use `--device cuda:0` for GPU execution or the default CPU. Use `--max-windows 64` for a small check. Preserve chronological input and avoid combining omitted activities or discontinuous windows: the waveform processing integrates the selected sequence. Consult the preprocessing manifests for excluded activities before calculating paper-protocol results.

`pulseformer_inference.py` provides the included fold-0 baseline waveform output. Its checkpoint is evaluated on participants 001–005. `original_sources/` preserves the helper/configuration dependencies required by the portable preprocessing script.
