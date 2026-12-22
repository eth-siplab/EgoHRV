# Three downstream proficiency seeds: BP + HRV

Matched seeds **0, 1, 2** are used for each of Ego, Exo and their paired late
fusion. The frozen BP deployment remains model 1; the seeds vary downstream
proficiency initialization and sampling, not the frozen BP estimator.
The original full-cohort splits and TRAIN-only fallback means remain fixed.

The existing epoch-15 **Exo seed 0** model is reused after recovering its final
evaluation. The earlier **Ego seed 10** score is retained in its original folder
but excluded from the three-seed statistics. The five new training jobs are
Ego 0/1/2 and Exo 1/2. Configuration, precision, architecture, frame/crop sampling,
15-epoch schedule and effective batch remain fixed. Each Ego run uses one GPU
and each Exo run uses two GPUs, matching the existing view-specific execution.

`status.json` records the queue and running jobs. The supervisor waits for the
pending final seed-0 evaluation/report, then schedules up to two view-model jobs
concurrently. It uses GPUs with at least 8,000 MiB free and excludes GPU 7.
Failed jobs retry at most twice after a ten-minute delay, using the existing
checkpoint-resume procedure. The source snapshot is fixed under `runtime_snapshot/`.

Each `seed_N/` contains the configuration, logs, checkpoints, predictions and
`proficiency_bp_hrv_metrics.json`. Ego + Exo + BP + HRV is computed within each
seed as equal Ego/mean-Exo softmax fusion; it is not a cross-seed ensemble.

After all three paired seeds finish, the supervisor writes:

- `three_seed_metrics.json`: all seed values and their summaries.
- `three_seed_table.csv`: per-scenario and overall means and standard deviations.
- `three_seed_table.tex`: mean plus/minus **sample** standard deviation (`ddof=1`).

The initial Ego seed-10 score (45.98%) and the old provisional Exo epoch-5
combined score (46.43%) are not substituted for any of these final paired seeds.
