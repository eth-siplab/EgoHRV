# BP variant versus the existing proficiency procedure

The reported 43.54% Ego + BP score is exploratory. It is not a matched BP
replacement result for the user's supplied table. The remaining Exo variant
and automatic table finalization were stopped on 12 November 2026; all outputs,
checkpoints, and source features were retained.

| Component | Existing repository HR configuration/code | BP variant that ran |
|---|---|---|
| Cohort | Existing Ego CSVs: 1,454 train / 160 val / 448 test takes | 1,107 train / 118 val / 356 test takes with complete locked-30s BP input |
| Split assignments | Existing benchmark CSVs | Existing assignments retained in the final run, but filtered; an extra participant-disjoint split was also created and was not used in the reported run |
| Physiological summaries | HR mean, standard deviation, minimum, maximum, mean successive difference | Mean and standard deviation of three surrogate-conditioned BP changes: six values |
| Physiological projection | HR branch defines LayerNorm(5), Linear(5,50), then a visual+50D classifier | New LayerNorm(6), Linear(6,128), GELU, dropout, then visual+128D classifier |
| Ego seed | 10 in the existing `egohr` YAML | 0 |
| Exo seed | 0 | 0 |
| Visual input | 16 frames, sampling rate 16, 448-pixel crops | Preserved |
| Epochs and optimizer | 15 epochs, SGD, LR 0.005, steps 11 and 14 | Preserved |
| Precision/execution | No BF16 option in the original code; configs specify four GPUs / total batch 4 | BF16, one GPU per view / batch 1, same configured effective batch 64 |
| Evaluation/checkpoints | Every five epochs | Every epoch |
| Ego/Exo reporting | Per-camera softmax, mean Exo probabilities, equal mean of Ego and Exo means | Same intended aggregation in the new finalizer, but no complete combined result yet |

Sources: `tools/create_split_files_egoexo4d.py`, `tools/ego_exo_results.py`,
`timesformer/datasets/egoexo4d.py`, `timesformer/models/vit.py`, and
`configs/EgoExo4D/TimeSformer_divST_16x16_448_ego_4gpus_{egohr,exohr}.yaml`.

The 30-second requirement comes from the supplied frozen EyeBP deployment,
not the proficiency task. Its input restriction does not justify silently
changing the proficiency evaluation cohort. An exact-cohort BP substitution
needs BP inputs for the shorter recordings, or an explicitly agreed change of
protocol. Do not fabricate or silently pad those measurements.

The working repository also contains prior HRV/ablation edits: the dataset
returns HRV sequences instead of the commented HR-summary return, and the old
physiology branch currently zeros its physiological vector. These predate the
BP integration. Consequently, the current working tree alone cannot establish
the precise active code state that produced the supplied paper table. Those
edits must be distinguished from the intended HR procedure when reconstructing
the matched run; they must not be reproduced blindly as active BP fusion.

The appropriate correction is to recover the table-producing configuration,
preserve its cohort, seeds, summaries, fusion capacity and reporting, and change
only the physiological input needed for BP. Existing cached BP outputs can be
reused where compatible. No corrected-protocol score has been produced yet.

## Subsequent user-authorized resolution

On 12 November the user instructed that short clips receive TRAIN mean tokens
and that training/evaluation restart. This is implemented in
`original_protocol_bp_mean/`: full original CSVs, TRAIN-only mean-token fallback,
HR-style summaries, 50D projection, original per-view seeds, and fresh FP32
training. See that directory's README and protocol provenance. The audit above
continues to describe only the prior exploratory run, not this restarted run.
