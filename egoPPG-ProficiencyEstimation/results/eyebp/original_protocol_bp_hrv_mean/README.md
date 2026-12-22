# Queued BP + HRV proficiency experiment

The user requested this additional method after the existing BP-only runs.
`queue_status.json` records its current state. It starts only after both BP-only
view models finish testing and their combined BP table exists.

The HRV input is the repository's existing interleaved predicted HR mean and
log-variance sequence, written by `egoPPG/ml/trainer/PhysNetSA_hrv_Trainer.py`
and loaded from `predicted_hrs_v/egoPPG/egoexo4d/TAKE_hrs.npy`. All 2,062 takes
were checked: files are present, even-length, nonempty and finite. This reuses
the existing HRV representation; it does not introduce newly calculated RMSSD
or SDNN measurements.

The method combines the existing 128D HRV temporal encoder (two Transformer
layers and learned attention pooling), the BP-only run's 50D BP projection, and
the visual CLS, followed by a four-class proficiency head. HRV sequences are
padded and masked using their true lengths. Both mean and log-variance channels
are used as in the active repository forward pass.

Original full splits, BP training-only mean-token fallback for short takes,
15-epoch schedule, FP32 precision, activation checkpointing and seeds (Ego 10,
Exo 0) are inherited from the BP-only experiment. No HRV values need imputation.
Fresh models are initialized from the same visual pretraining; earlier BP-only
or HRV classifiers are not reused as trained joint classifiers.

After the dependency completes, Ego training uses GPU 0 and Exo training uses
GPUs 3/6. GPU 7 is excluded. The queued experiment has a pinned source snapshot
in `runtime_snapshot/`. Its `protocol.json` records every HRV file hash, split,
length, source paths, and runtime source hashes.

Output subdirectories are `video_ego_bp/` and `video_exo_bp/` for compatibility
with the common reporting script; within THIS directory both contain the joint
BP + HRV method. Reports are explicitly named `proficiency_bp_hrv_table.tex`,
`proficiency_bp_hrv_table.csv` and `proficiency_bp_hrv_metrics.json`.
They include Ego + BP + HRV, Exo + BP + HRV, and equal-weight fusion of Ego
softmax with mean Exo-camera softmax, overall and per scenario.
