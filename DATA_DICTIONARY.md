# Numerical Records

## Main OCR Records

Each row in `data/projection/*_samples.parquet` is an emitted OCR prediction for one page,
condition and trace. Matched rows provide Scope A observations. Unmatched predictions are
retained for acceptance counts but do not have a verified recognition-correctness event.
Each detection row summarizes a page-condition-trace exposure, including exposures without OCR
predictions. All records in this projection use the primary matching IoU of 0.50.

| Field | Meaning |
|---|---|
| `dataset`, `split` | Benchmark and validation/test role. |
| `image_id` | Coded page identifier; not the original document name. |
| `gt_id`, `prediction_id` | Within-page annotation or prediction index. |
| `matched` | Whether one-to-one matching assigned the prediction to an annotation. |
| `raw_conf` | Emitted scalar confidence. |
| `correct` | Correctness at normalized edit distance <= 0.10, for matched predictions. |
| `correct_ned_0.0`, `correct_ned_0.05`, `correct_ned_0.2` | Alternative correctness labels. |
| `reconstruction_mode`, `codec` | Image reconstruction mode and codec. |
| `nominal_budget_bits`, `actual_total_bits` | Allowed transmitted-bit budget and accounted transmitted bits. |
| `loss_rate` | Bernoulli loss parameter; burst profiles use their named parameters instead. |
| `trace_seed`, `channel_seed` | Nominal trace identifier and actual derived random seed. |
| `channel_model`, `burst_profile` | Loss model and, where applicable, burst profile. |
| `experiment_arm` | Primary, codec-holdout or burst-holdout arm. |
| `budget_infeasible` | Whether the required representation could not fit the budget. |
| `matching_iou_threshold` | Matching threshold used for the record. |
| `n_gt`, `n_predictions`, `n_matched` | Annotation, prediction and matched counts for one exposure. |
| `n_missed_gt`, `n_unmatched_predictions` | Unmatched annotation and prediction counts. |
| `missed_gt_ids`, `unmatched_prediction_ids` | Within-page indices supporting those counts. |

Clean anchors have no stochastic trace or transmission budget: `trace_seed`, `channel_seed`,
`nominal_budget_bits`, `loss_rate` and `burst_profile` are null. Their
`codec` and `channel_model` are the string `none`, and `actual_total_bits` is zero because the
native page bypasses transmission. A null value is not a numerical zero. Ground-truth counts
recur across conditions and count annotation exposures, not distinct annotations across the study.

On unmatched predictions, `gt_id` is null and `correct` retains the original stored sentinel `0`, while the three
alternative-label fields are null. This sentinel is not a verified recognition error. Filter
`matched == true` before using any correctness field for calibration or recognition accuracy.
Unmatched predictions remain available for detection and acceptance counts.

## Category Values

- `dataset`: `sroie`, `funsd`; `split`: `val`, `test`.
- `reconstruction_mode`: `clean`, `full_page`, `tiled`, `base_crops`.
- `codec`: `none`, `webp`, `jpeg`, `jp2`.
- `channel_model`: `none`, `bernoulli_packet_loss`, `gilbert_elliott`.
- `burst_profile`: null, `short_burst`, `medium_burst`, `severe_burst`.
- `experiment_arm`: `primary`, `codec_holdout`, `burst_holdout`.

## Oracle-Crop Records

The two compressed JSONL files in `data/oracle/` contain the same 246,410 crop-condition units
for PaddleOCR and TrOCR. They include validation and test observations. `confidence_interface`
identifies the emitted score definition. The remaining fields have the meanings above.
These are recognition-only comparisons; no full-page detector runs on these crops.

## Repeated Observations

Keep page, trace and condition membership when resampling. Do not treat rows as independent.
Page aliases preserve the original sort order so the seeded bootstrap draws the same groups.
The exported labels are supplied measurements. Document text and coordinates are deliberately
absent, so their correctness cannot be independently rederived from this numerical export alone.

## Alternate Matching Thresholds

`data/iou/` contains matched primary-arm observations at IoU 0.30 and 0.70.
Each row contains `dataset`, coded `image_id`, `split`, `reconstruction_mode`,
`matching_iou_threshold`, `raw_conf` and `correct`. It uses the same coded page
identities as the primary projection. Repeated observations retain their original
row weights. These files support descriptive refitting and point estimates, not
trace-cluster bootstrap inference, because they omit trace and condition keys.
