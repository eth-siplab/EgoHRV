# Full-cohort BP proficiency restart

This run implements the user's 12 November instruction to use TRAIN mean tokens
for short takes and restart training/evaluation. It uses fresh visual-pretrained
models and does not resume the previous exploratory BP models.

Original CSV contents, ordering, camera views and labels are copied byte for byte:
1,454 TRAIN / 160 VAL / 448 TEST takes. All original Exo camera rows are retained.
There is no participant-based reassignment or coverage filtering in this run.

The fallback is the token-weighted mean of frozen outputs from available TRAIN
takes only, fitted separately for BP changes, 96D joint tokens and 147D full
tokens. VAL and TEST never enter that calculation. Each short take receives one
mean token at each representation level. No raw video is padded and the BP
predictor is not called on synthetic video. Flags distinguish the imputed tokens
from actual frozen-model outputs.

The active classifier uses the BP changes: the same five statistics defined by
the HR loader (mean/std/min/max/mean successive difference), separately for SBP,
DBP and MAP. One-token inputs have std and mean successive difference zero.
The 15 inputs pass through LayerNorm and a linear projection to 50D before
concatenation with the visual CLS and four-class classifier, matching the HR
branch's projection capacity. BP inputs remain surrogate-conditioned features,
not calibrated physiological measurements.

Original HR-configured seeds are retained: Ego 10, Exo 0. The original 15-epoch
SGD/LR schedule, frame/crop sampling, five-epoch evaluation/checkpoint intervals,
and test crops are retained. Training uses FP32, not BF16. Activation checkpointing
recomputes blocks to fit GPU memory; forward/gradient equivalence is tested.
Ego runs on GPU 0; Exo uses DDP on GPUs 3 and 6, with batch one per device and the
existing effective batch 64. GPU 7 is not used. Hardware parallelism differs
from the four-GPU source configuration; the effective batch is preserved.

`protocol.json` and `model1/index.json` contain the mean-fit training take list,
source hashes, token counts and imputation list. `training_mean_tokens.npz`
contains the fitted values. Fallback counts: TRAIN 347, VAL 42, TEST 92.

`ego_training.log`, `exo_training.log` and `running_jobs.json` identify active jobs.
The table finalizer waits for both complete test outputs, averages Exo-camera
softmax vectors per take, and averages Ego and mean Exo probabilities equally,
as in `tools/ego_exo_results.py`. It produces `proficiency_bp_table.tex`, CSV
and JSON results here. The original supplied baseline columns remain reference
numbers; no unsupported claim of reproducing those exact historical numbers is made.
