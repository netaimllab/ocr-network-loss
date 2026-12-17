# Analysis Methods

## Study Population and Events

The study uses 106 SROIE pages (53 validation, 53 test) and 60 FUNSD pages (20 validation,
40 test). Pilot pages are excluded. Validation and test roles separate calibration fitting from
evaluation; they do not establish independence from OCR checkpoint training.

Scope A evaluates recognition correctness on one-to-one prediction/annotation matches at
intersection over union (IoU) of at least 0.50. Correctness means max-length-normalized
Levenshtein distance at most 0.10 after NFKC normalization, case folding and whitespace collapse.
Scope B separately counts matched predictions, missed annotations and unmatched predictions.
Missing Scope A support has undefined calibration error, not zero error.

## Generation and Correction

An abridged original generation protocol is in `generation_protocol.md`. It retains the
scientific settings and dated amendments. It predates the post-review correction and does not
describe every revision analysis. The original run identity is `confirm-v2p3-20260716-01`.

The revision changes crop placement from the unpadded proposal box to the padded, page-clipped
rectangle used for extraction. It retains page order, inputs, OCR proposals, allocation, checkpoints,
channel seeds and encoded bit costs. All 166 pages and 80 affected condition-trace exposures per page were rerun.
The corrected run identity is `array-r1-geometry-20261116-01`. Other reconstruction modes retain
their original observations.

The primary compressed grid uses WebP, three reconstruction modes, four budgets, four loss rates
and five nominal trace seeds. Each page has one clean anchor and 240 compressed condition-trace exposures.
`generation_settings.json` records the complete matrix, model identities and crop configuration.
Packet loss is simulated. The actual channel seed is the nominal seed plus 17 times the dataset
page index. Indexing restarts in each dataset. Channel state starts good for each call, transitions
before each packet-loss draw and does not reset between tiles in the combined sequence.
Reconstruction metadata, including crop bounds and expected stream lengths, is assumed
available at the decoder independently of packet loss. The simulation uses nominal header
and bookkeeping costs rather than a serialized control channel.
Nominal forward error correction contributes overhead but does not recover erased packets.
A full-page stream is decoded only when every packet arrives. At a fixed budget, its surviving
image and scores equal their zero-loss counterparts. Full-page loss and burst holdouts therefore
measure calibration among surviving observations, not partially decoded images.

## Fitting and Inference

The primary mapping is nondecreasing isotonic regression. It is fitted on validation rows only;
target scores outside the fitting range receive the fitted endpoint probability. Each transfer comparison evaluates both mappings on the same target-test observations.
Clean-versus-compressed comparisons instead pair observations of the same annotation.

Each primary bootstrap resamples validation pages and traces within pages, refits the mapping,
then resamples test pages and traces. It keeps observations within a page-trace cluster together.
Condition and score-interface source/target fits use common cluster support and shared fitting
weights. Cross-domain fits use independent validation-page draws.

There are 2,000 replicates per evaluable comparison. The revision root seed is 20261116, with
a fixed seed increment of 7919 between contrasts. It differs from the original analysis seed; finite-replicate
interval endpoints can therefore change even for unchanged point estimates. Bootstrap multiplicities
are implemented as weights. One-class fits and empty-support replicates are recorded.

Platt and scalar-score temperature scaling are also compared with raw confidence using the
same nested refitting and test draws as isotonic in each dataset-mode cell. Platt fits use
scikit-learn logistic regression with C=1 and max_iter=1000. Temperature fits use 60
golden-section iterations on log T over T in [0.05, 20]. One-class fitting samples return the
observed class probability. Identical score-label pairs are combined with their observation
weights; this leaves the fitting objective unchanged. These are calibrator-versus-raw contrasts,
not inferential comparisons between calibrators. Secondary cross-domain analyses also fit
Platt and temperature mappings on source and target validation data separately and evaluate them
on identical target-test observations. They use the same 2,000 nested replicates and per-contrast
seeds as the primary isotonic domain comparisons. All 16 secondary contrasts are reported.

Descriptive matching sensitivity repeats one-to-one matching at IoU 0.30 and 0.70 and fits
isotonic mappings on the matched validation rows at each threshold. It reports raw and isotonic
ECE, Brier score and NLL for both datasets and all four modes, with validation/test support.
The numerical records include the corrected crop observations and unchanged observations for
other modes. No bootstrap inference is assigned to these descriptive point estimates.

Improvement requires the upper endpoint of the paired 95% percentile interval to be below zero,
separately for ECE, Brier score and NLL. ECE uses 15 equal-width bins. NLL clips probabilities to
[1e-12, 1-1e-12]. Transfer equivalence requires the complete 90% interval for cross-fit minus
target-fit ECE to lie within +/-0.02; +/-0.01 is a sensitivity margin. Intervals wholly outside a
margin support non-equivalence; other intervals are inconclusive. The equivalence inclusion
rule and both margins were prespecified. The three-way interpretation was introduced after the
original analysis, as recorded in the post-analysis codec amendment. One-class or structurally
identical holdouts cannot support a positive equivalence conclusion.

The original condition family has 72 holdouts. Codec comparisons remain reported, but were excluded
post hoc from the retained 60-holdout summary because their generic rate-control settings do not
establish matched codec operating points. That exclusion was not prespecified.

## Additional sensitivity analyses

The following analyses were added after peer review. They were not prespecified.

All five leave-one-trace-out analyses omit one nominal trace throughout fitting and evaluation;
clean anchors remain. Whole-page resampling keeps all observed traces together. The cross-domain
linked-seed analysis multiplies page weights by Poisson(1) weights shared wherever the same actual
seed occurs, including across fitting and evaluation roles. This is a dependence sensitivity,
not a proof of exact interval coverage.

Pooling diagnostics compare pooled ECE with condition-level means. Equal-page and equal-condition
weights give each group with observations the same total weight. Fixed-map results and separately reweighted
validation fits distinguish changes in evaluation weights from changes in the fitted mapping.

Transfer diagnostics report fitting/test support, label counts, score quantiles, source-range
clipping and probability differences. Acceptance diagnostics use thresholds 0.80, 0.90 and 0.95.
Correctly accepted matches are divided by all annotation exposures, including missed annotations;
accepted unmatched predictions are counted separately. Raw and isotonic risk curves use identical
matched coverage and expected random ordering within ties. These diagnostics are descriptive.

Split/merge-aware evaluation uses official CLEval commit
`513623c4a5833bebf61ae90da205f40ec6cf22d7` and its standard granularity penalties. It covers an
outcome-independent 24-page sample over 61 conditions (1,464 page-condition exposures), followed
by all 93 test pages with one clean anchor and 240 compressed condition-trace exposures
per page (22,413 page-level evaluations). FUNSD entity
and native-word annotations are evaluated separately. Character recall and one-to-one annotation
correctness have different denominators. The numerical repository contains aggregate character
results; regeneration requires the original annotations and OCR transcriptions.

## Checkpoint Exposure

The evaluated TrOCR checkpoint is `microsoft/trocr-base-printed` at revision
`93450be3f1ed40a930690d951ef3932687cc1892`. The model card and Microsoft release document
SROIE fine-tuning. Exact image-level overlap with this study is unresolved. PaddleOCR documentation
does not establish image-level training membership for the evaluated PP-OCRv6 medium checkpoints.
No training-disjointness claim is made for either interface.

- TrOCR model card: https://huggingface.co/microsoft/trocr-base-printed
- Microsoft release: https://github.com/microsoft/unilm/tree/master/trocr
- PaddleOCR release: https://github.com/PaddlePaddle/PaddleOCR/releases/tag/v3.7.0
- CLEval: https://github.com/clovaai/CLEval


## Analysis correction after generation, 21 July 2026

After generation completed, analysis preflight found that the condition-holdout code raised an
error for a complete detection partition with no matched recognition rows. Amendment 12.2 had
already required such conditions to remain unevaluable and count against broad stability.
Amendment 12.8 corrected that behavior, streamed large inputs and restricted headline detection
and paired summaries to test pages. It pooled observations within each page before
computing page summaries. It did not change generation, labels, matching, observations or the
prespecified empty-support rule. The source protocol hash, amendment hash and scientific summary
are in `analysis_correction_history.json`.

## Secondary metrics and numerical verification, 17 November 2026

The analysis uses the corrected observations to calculate the secondary metrics listed in
the generation protocol: adaptive calibration error (ACE), maximum calibration error (MCE), logistic calibration
intercept and slope, area under the risk-coverage curve (AURC), and coverage at target risks
0.05, 0.10 and 0.20. Undefined fits and numerical failures are reported separately, not as zero.
These are descriptive summaries, not new confirmatory tests. Test-derived coverage is not an
operational threshold selected on validation data. Numerical comparison also checks interval
sign and the two prespecified equivalence boundaries exactly, in addition to numeric tolerance.


### Logistic calibration and binning

The logistic diagnostic minimizes mean log loss using analytic derivatives. It checks the
gradient, Newton step and positive curvature, rather than relying only on the optimizer status.
Fits are undefined when labels contain only one class, logits are constant, or complete or
quasi separation prevents a finite solution. A solver that does not converge is reported as failed. All 32 current fits are finite.
These diagnostic fits are not the mappings used in the primary calibration comparisons.

ACE forms up to 15 quantile bins. Nominal equal-count boundaries move right to the end of a
tied-score block; repeated boundaries are merged. Bins can be unequal in size or fewer than 15.
Each bin's absolute accuracy-confidence gap is weighted by its observation count divided by
the total count. The rule depends only on scores and is invariant to observation order.
This tie convention was not prespecified.
The secondary outputs also record MCE bin counts. Primary fixed-bin ECE analyses are unchanged.

Paired clean-versus-compressed bootstraps use seed
`20261116 + dataset_index * 1000000 + condition_index * 7919`, with SROIE index 0 and FUNSD
index 1. Conditions are enumerated in the sorted tuple order used by the paired analysis.
The primary workflow uses its separately documented contrast offsets. A changed seed can move
a finite-bootstrap endpoint across a margin when the estimate lies near that boundary.
