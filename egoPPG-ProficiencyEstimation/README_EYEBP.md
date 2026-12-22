# Proficiency estimation using frozen EyeBP

**Current full-cohort restart (12 November):**
[original_protocol_bp_mean/README.md](results/eyebp/original_protocol_bp_mean/README.md).
Per the user's instruction, short takes receive token means fitted on TRAIN only.
All 1,454/160/448 original take assignments are retained. Fresh FP32 models use
HR-style BP summaries and the 50D projection, with Ego seed 10 and Exo seed 0.
Training is active on GPU 0 (Ego) and GPUs 3/6 (Exo). The earlier covered-cohort
128D-fusion results and commands below describe the superseded exploratory run.

The downstream integration supports the three portable models in
`/mnt/scratch/bdemirel/EyeBP_locked_30s`. Run each separately; model 1 is the
default (original fold 9, seed 1), model 2 is fold 5/seed 2, model 3 is fold 7/seed 1.
These replace the earlier 33-model/fold-0 deployment. Do not select a model using
proficiency TEST scores.

EgoExo4D has no measured initial BP. Extraction always passes `--uncalibrated`.
The three predicted changes and both feature banks are **surrogate-conditioned
transfer features**, not calibrated BP measurements. Changes are relative to
initial BP; never cumulatively sum them. Aria2-to-Aria1 transfer is unvalidated.

## Task and existing synchronization

The prediction target is demonstrator proficiency: Novice (0), Early Expert (1),
Intermediate Expert (2), Late Expert (3). BP changes and frozen representations
are inputs to this classifier. The BP-only classifier is the primary lightweight
experiment; video + BP uses the existing TimeSformer four-class classifier.
This is not a BP-accuracy evaluation on EgoExo4D.

The primary experiment preserves the repository's original train/val/test take
assignments (1,454/160/448) and verifies their labels against the official
proficiency annotations. Results include overall and per-scenario proficiency
accuracy, balanced accuracy, macro F1, and confusion matrices. Participant
intersection counts are recorded as a property of that existing protocol.
The separate participant-disjoint split below is optional, not a replacement.

Use the already synchronized export and its existing saved manifest:
`/mnt/scratch/bdemirel/egovital_processed/manifests/egoexo4d.jsonl`.
`extract_egoexo_eyebp.py` reuses the timing origins from
`egovital/preprocessing/native.py`: MP4 origin is `et_first_observed_sec`, and
right-IMU origin is `imu_first_timestamp_sec + overlap_start_relative_sec`.
It retains the source eye-half order without an extra mirror, as in the existing
EgoVital preprocessing. No new synchronization or source-file modification occurs.
This reuse records the prior export convention; it does not independently
validate Aria1 eye orientation against the Aria2 training domain.

For every complete 30s interval the extractor removes filler observations while
preserving their timestamps, area-resizes each eye, interpolates onto the 900-frame
30Hz grid, and computes the deployment's exact native right-IMU descriptors.
It skips windows with incomplete eye coverage or an observed eye gap over 0.25s,
and records exclusions. Recurrent history resets per take; gaps retain elapsed
time. Each loaded frame window can feed all selected models separately.

Of the original proficiency splits, the manifest has at least one complete 30s
interval for 1,107 train, 118 val and 356 test takes. Shorter takes cannot be
processed by this locked model without inventing/padding observations. The
extractor writes `covered_splits/`, preserving original split assignments and
labels for the usable takes. Use those exact files for all baseline comparisons;
additional quality exclusions are reported in `status.json`.

## Run the proficiency experiment

Run from this directory with the local environment:

```bash
PY=/local/home/bdemirel/anaconda3/envs/hrv_ego/bin/python
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$PY" -B tools/run_eyebp_proficiency.py \
  --output results/eyebp/corpus --models 1 --device cpu --threads 4
```

The command first extracts frozen features, then fits proficiency classifiers for
`bp`, `joint` and `full`. It saves `proficiency_summary.csv`, official-label-checked
metrics (including per-scenario accuracy), predictions and fitted classifier
parameters. Model 1 is the default; `--models 1 2 3` compares all three separately.
`--resume` continues completed take exports under the same extraction configuration.
No BP head or backbone is retrained. CPU extraction is lengthy; use an available
GPU via `--device cuda:0` when appropriate (physical GPU 7 is reserved).

A completed real-data smoke run in `results/eyebp/smoke_real/` processed two takes,
two chronological windows each, with all three models. It validates real feature
extraction and stateful inference, not proficiency accuracy.

## Environment and cache

Run from this directory. The local `hrv_ego` environment has the needed PyTorch,
NumPy, scikit-learn, PyAV, projectaria-tools and TimeSformer dependencies:

```bash
PY=/local/home/bdemirel/anaconda3/envs/hrv_ego/bin/python

# Replace the input glob with actual aligned NPZ paths. Repeat for model 2 and 3,
# each using its own output directory.
"$PY" -B tools/prepare_eyebp_features.py \
  --inputs /path/to/aligned_takes/*.npz \
  --model 1 --device cpu --output results/eyebp/model1

# Alternatively, cache existing uncalibrated deployment outputs:
"$PY" -B tools/prepare_eyebp_features.py \
  --exports /path/to/model1_exports/*.npz \
  --model 1 --output results/eyebp/model1
```

The preparation command invokes the deployment without changing checkpoints,
retains its window exports, and builds `TAKE.npz` files plus a source-hashed
`index.json`. It rejects mixed model IDs, calibrated outputs, nonfinite values,
overlapping/unordered windows, and duplicate/noncontiguous take exports. Missing
takes fail explicitly at evaluation/loading; no implicit cohort filtering occurs.
Existing cache files are never overwritten.

Each take uses concatenated window means and population standard deviations:

| Bank | Windows | Pooled dimension |
|---|---|---:|
| `bp` | surrogate-conditioned SBP/DBP/MAP change | 6 |
| `joint` | frozen 96D joint representation | 192 |
| `full` | frozen 147D features including IMU/history/BP0 | 294 |

Pooling uses the full take, appropriate for offline take-level proficiency.
It is not clip-local or causal online prediction. Frozen-feature classifiers
measure representation transfer; they do not isolate the contribution of BP.

## Optional participant-disjoint evaluation

Prepared splits are in `results/eyebp/participant_disjoint_splits/`:
1,458 train takes (196 participants), 155 validation takes (22 participants),
448 test takes (59 participants), zero participant overlap.
The original test CSV is preserved exactly. Legacy train and val were pooled,
the test participant's development take `indiana_music_03_5` was excluded, and
10% of development participants were assigned to validation with seed 0.
All four classes occur in each split; source split files were not changed.

To reproduce in a new destination:

```bash
"$PY" -B tools/create_eyebp_splits.py \
  --source /local/home/bdemirel/Projects/EgoExo4D/TimeSformer/egoexo4d/ego/splits \
  --takes-json /mnt/scratch/bdemirel/egoexo4d_eye_imu_v2/takes.json \
  --output results/eyebp/participant_disjoint_splits_new
```

Fit a BP-only probe (repeat for banks `joint`/`full` and each model):

```bash
"$PY" -B tools/evaluate_eyebp_proficiency.py \
  --splits results/eyebp/participant_disjoint_splits \
  --takes-json /mnt/scratch/bdemirel/egoexo4d_eye_imu_v2/takes.json \
  --cache results/eyebp/model1 --model 1 --bank bp \
  --output results/eyebp/probe_model1_bp
```

For the primary original protocol, use `corpus/covered_splits`, `corpus/model1`
and `--allow-participant-overlap`, as the end-to-end command does. Supply both
official annotation files using `--annotations` to verify labels and obtain
scenario reports.

The probe standardizes and fits on TRAIN only, chooses regularization by VAL
balanced accuracy, then reports accuracy, balanced accuracy, macro F1 and a
confusion matrix. It saves take IDs, probabilities, numeric model parameters,
source hashes and protocol metadata. Exo CSVs deduplicate views into one take.
Participant overlap fails by default; `--allow-participant-overlap` is only for
explicit reproduction of the old protocol. Compare all methods on the same
coverage and participant-disjoint splits.

## Video + BP

```bash
"$PY" -B -m tools.run_net --cfg configs/EgoExo4D/TimeSformer_egobp.yaml

# Frozen full representation instead of the six BP summary values:
"$PY" -B -m tools.run_net --cfg configs/EgoExo4D/TimeSformer_egobp.yaml \
  DATA.BP_FEATURE_BANK full DATA.BP_FEATURE_DIM 294 \
  OUTPUT_DIR results/eyebp/video_full_model1
```

For models 2/3, change `DATA.BP_MODEL`, `DATA.BP_FEATURE_DIR` and `OUTPUT_DIR`.
The dataset returns `[video, pooled_bp_vector]` using standard batching, bypasses
legacy HR/HRV files, validates model/bank dimensions, and reuses each take's cache
for all camera views. The model projects BP to 128 dimensions and concatenates
it with the visual CLS before classification; gradients flow through the BP
projection. EyeBP remains frozen/offline. `USE_BP` is mutually exclusive with
the legacy `USE_PHYS`/`USE_HRV` branches. Use a fresh output directory and the
configured visual pretraining rather than a legacy HR-fusion checkpoint.

The old `USE_PHYS` branch currently zeros its physiology features as a preexisting
ablation; the new BP branch has its own active fusion. Evaluate video-only and HRV
baselines on the same coverage-matched original splits for a comparable experiment.

## Checks

```bash
OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  "$PY" -B -m unittest discover -s tests -v
```

Nine tests cover cache contracts, provenance, duplicate-history protection,
participant leakage, official proficiency target mapping, existing export timing
origins/native IMU reuse, BP fusion gradients/input sensitivity for all banks, and Exo per-take probability averaging.
Additional local checks loaded/hash-verified all three locked models and ran
synthetic CPU inference; exercised deployment CLI → take cache → synthetic
BP-only fitting; and decoded a real EgoExo4D video with a synthetic BP cache to
verify the dataset bypasses HR/HRV. Synthetic checks are software validation,
not model performance or physiological validation.

## GPU table runs

The active model-1 extraction was moved from CPU to GPU 0, preserving completed
CPU take exports. `corpus/device_migration.json` records that transition: existing
exports are FP32, subsequent GPU visual features use deployment-default BF16
with FP32 BP heads. `run_schedule.json` records the queued work and provisional ETA.

`run_eyebp_video_experiment.py --view ego|exo --wait-for-features` waits for the
full common BP cache, prepares view-specific original-cohort split CSVs, then
runs the existing 15-epoch TimeSformer training/testing at 16 frames and 448px.
The queued Ego run uses GPU 0 and Exo uses GPU 3. BF16 autocast reduces memory;
batch size is 1 with effective batch size 64 via the existing accumulation.
The architecture, frame count, crop size, optimizer and epoch schedule are retained.
GPU 7 is not used. The optional `SOLVER.USE_BF16` flag defaults to false for all
preexisting experiments.

`finalize_eyebp_table.py --wait` automatically produces
`corpus/proficiency_bp_table.tex`, `.csv` and `proficiency_bp_metrics.json`
when both video + BP test predictions are ready. It averages Exo-camera softmax
probabilities per take, then averages that vector equally with Ego softmax,
matching the existing Ego/Exo reporting code. The template's original baseline
numbers remain explicitly labeled references from another cohort; the generated
BP columns themselves use exactly the same shared test takes.

Logs are `proficiency_gpu_run.log`, `video_ego_bp_run.log`,
`video_exo_bp_run.log` and `table_finalize.log` under `results/eyebp/`.
