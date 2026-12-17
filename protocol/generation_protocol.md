# Generation Protocol

This abridged protocol describes the original experimental settings and amendments
through 12.7. It describes the generation records, not the smaller numerical files
distributed here. See [Analysis methods](revision_methods.md) for later corrections
and [the README](../README.md) for the analysis commands.

## Corrective Experimental Protocol v2

## Calibrated document OCR confidence under transmission degradation

**Original generation version:** `v2.3-2026-07-16`.

The estimands, matrix, metrics, and decision rules were frozen as protocol `v2-2026-07-13` before
the public-data pilot. Post-pilot amendments 12.2-12.7 correct implementation defects, enforce
pilot-confirmatory separation, and make the already-frozen tight-budget condition executable.
They define protocol `v2.3-2026-07-16`, which is mandatory for confirmatory generation. The archived
`v2-2026-07-13` bundle remains readable only when `purpose=pilot`; it is invalid as confirmatory
evidence.


## 1. Scientific Scope

The study asks whether OCR confidence is calibrated against annotation-grounded recognition
correctness under tested transmission conditions, and whether a fitted mapping transfers across
document domains or confidence interfaces.

The study does not assume or claim that:

- transmission degradation causes observed miscalibration;
- miscalibration is intrinsic to an OCR architecture;
- calibration is loss-, budget-, codec-, domain-, or architecture-invariant;
- Paddle-to-TrOCR differences isolate recognizer architecture; or
- this work contributes a new calibration algorithm.

The evaluation combines annotation-based recognition labels, calibration estimates,
transfer-equivalence tests and Scope B detection counts under simulated channels.
Question answering and retransmission-policy experiments are outside this study.

## 2. Estimands

### 2.1 Scope A: recognition calibration conditional on detection

For each emitted prediction assigned one-to-one to a GT region at IoU >= 0.50, estimate

`P(NED(normalize(prediction), normalize(GT)) <= 0.10 | emitted confidence)`.

Unmatched predictions and missed GT regions are excluded from Scope A and reported in Scope B.
The independent sample size is the number of pages, not the number of regions. The pooled
dataset/mode estimand retains every matched row in the frozen condition/trace grid exactly once;
recognizer outputs are never de-duplicated. The grid is balanced by design, while the number of
matched predictions remains outcome-dependent by definition of Scope A. Condition-stratified
summaries are mandatory beside every pooled result.

### 2.2 Scope A-paired: condition comparisons

Clean-versus-degraded comparisons use common `(dataset, page_id, gt_id,
confidence_interface)` units detected in both conditions. The clean counterpart is paired with
each degraded trace, and page/trace clusters are resampled jointly. Operational condition-specific
Scope A summaries may also be reported but cannot establish a degradation association alone.

### 2.3 Scope B: end-to-end detection

For every page and condition, report one-to-one matches, unmatched predictions, missed GT regions,
detection precision, recall, and F1. Report micro totals and page-level distributions. Scope B must
appear beside condition-level Scope A results.

## 3. Frozen Labels and Matching

Text normalization is `collapse_whitespace(casefold(NFKC(s)))`. The primary label is NED <= 0.10;
descriptive sensitivities are exact normalized match, NED <= 0.05, and NED <= 0.20.

Predicted and GT boxes are mapped to one coordinate system. A positive-area source box is scaled by
nearest-integer endpoint rounding; if rounding collapses an axis, its upper endpoint is advanced to
preserve exactly one transmission pixel on that axis. Maximum-total-IoU bipartite assignment
with dummy unmatched nodes is solved; each prediction and GT unit is used at most once. OCR runs
once per reconstruction, after which assignments at IoU 0.30, 0.50, and 0.70 are archived. IoU
0.50 is primary. Rows archive prediction/GT IDs and boxes, IoU, texts, confidence, correctness,
condition, bit accounting, model/code identity, and run identity.

SROIE uses annotated text-line boxes. FUNSD uses its annotated form/entity boxes. Cross-domain
findings are therefore transfer across the complete dataset/annotation domains, not a pure
document-style causal effect.

## 4. Pages, Splits, and Clean OCR Cache

- Use the fixed page-level splits recorded in each dataset manifest.
- Fit mappings on every eligible non-pilot validation page and evaluate once on every eligible
  non-pilot test page.
- SROIE uses the seeded held-out validation/test partitions from its public labeled pages with seed
  `20260101`; FUNSD uses a seeded validation subset of official train and official test.
- Confirmatory runs have no page cap or first-N selection after excluding every frozen pilot page.
- Pilot and confirmatory page sets are disjoint by both page ID and image SHA-256. Confirmatory
  manifests require the archived pilot manifest, record its hash and excluded page identities, and
  fail if either split has no remaining page.
- Pilot pages use a separate `purpose=pilot` manifest and cannot enter confirmatory estimates or
  paper results, or alter hypotheses, thresholds, calibrators, or equivalence margins.
- Immutable page manifests archive ordered IDs, split, source-manifest hash, image paths/hashes,
  seed, and selection policy. Existing manifests are validated, never overwritten.
- The base-plus-crops substrate uses a strict immutable clean-page OCR cache built with the same
  pinned Paddle model directories as generation. Allocation may use emitted OCR text/score,
  geometry, and fixed priors only. GT annotations, GT field values, and synthetic fallback regions
  are prohibited. Zero-detection pages remain explicit valid cache entries.

## 5. Confidence Interfaces and Mappings

Paddle full-page OCR uses its emitted recognition score. The oracle-crop replication uses
PaddleOCR's recognition-only `TextRecognition` module and its `rec_score`; no detector is run in
the crop. TrOCR uses the geometric mean of generated-token probabilities. Cross-system results are
called score-interface transfer, not recognizer causality.

Required mappings are raw confidence, isotonic regression, Platt logistic scaling, and scalar-score
temperature scaling `sigmoid(logit(score) / T)`. The latter is not model-logit temperature scaling.
Isotonic is the prespecified primary mapping; Platt and scalar-score temperature are mandatory
comparators. All mappings are fitted on validation pages only.

## 6. Confirmatory Matrix

The clean anchor is the original native RGB page. Loss 0 after compression is a compressed/no-loss
control, not clean.

### 6.1 Primary PaddleOCR matrix

- datasets: SROIE and FUNSD validation/test pages;
- reconstruction: clean, full-page, uniform 4x4 tiles, base-plus-crops;
- primary codec: WebP;
- transmitted-bit budgets: 40,960; 81,920; 163,840; 327,680;
- Bernoulli residual packet losses: 0.00; 0.05; 0.10; 0.20; and
- channel trace seeds: 20260101, 20260108, 20260115, 20260122, 20260129.

The clean anchor runs once per page. Compressed methods use common random-number seeds. Archive
payload, header, metadata, FEC overhead, feedback, retransmission, and total bits.

Base-plus-crops targets a 512-pixel-long-side base and 45% of the transmitted-bit budget. To make
that mandatory base feasible at every frozen budget, fit it with quality ladder `(20,15,10,5)` at
resolution scales `(1,.75,.50,.35,.25,.18,.12,.08,.05,.03)`, taking the first fitting pair before
allocating crops. The complete `RoiConfig` is archived in main and score-interface manifests. Any
remaining over-budget confirmatory row is a hard generation failure.

### 6.2 Robustness arms

- codec holdout: JPEG and JPEG2000; full-page/tiled; budgets 81,920 and 163,840; losses 0 and 0.10;
  all five traces;
- burst holdout: three frozen Gilbert-Elliott profiles; WebP full-page/tiled; budgets 81,920 and
  163,840; all five traces.

The profile parameters `(p_good_to_bad, p_bad_to_good, loss_good, loss_bad)` are:

- `short_burst`: `(0.02, 0.50, 0.005, 0.50)`;
- `medium_burst`: `(0.01, 0.20, 0.005, 0.70)`; and
- `severe_burst`: `(0.005, 0.10, 0.010, 0.90)`.

Each trace starts in the good state. The complete parameter map is archived in the run manifest.

Pillow must successfully encode JPEG, JPEG2000, and WebP before generation. Codec fallback is
prohibited.

### 6.3 Score-interface replication

Use identical oracle GT crops for Paddle `TextRecognition` and
`microsoft/trocr-base-printed@93450be3f1ed40a930690d951ef3932687cc1892`. Use clean plus WebP
full-page/tiled, budgets 81,920 and 163,840, losses 0 and 0.10, and all five traces. This is a
secondary reduced matrix.

## 7. Primary Analyses and Decision Rules

1. Compare every fitted mapping with raw confidence on identical test rows using ECE, Brier, and
   NLL with nested refit intervals.
   - An **ECE-specific improvement** may be claimed only when the upper endpoint of the nested 95%
     interval for calibrated-minus-raw ECE is below zero.
   - A **general calibration improvement** may be claimed only when that rule holds separately for
     ECE, Brier, and NLL. If fewer than all three rules pass, report metric-specific results and do
     not summarize them as an overall calibration improvement.
   - These decisions are dataset/mode-specific. A broad statement spanning datasets or modes
     requires every named dataset/mode result to satisfy the relevant rule.
2. Compare clean with each compressed condition on Scope A-paired units; report Scope B beside it.
   Use association language, not causal degradation language.
3. Test cross-domain transfer in both directions: source-validation fit versus target-validation fit
   on identical target-test rows.
4. Equivalence uses the complete 90% nested-bootstrap interval for paired ECE difference. The
   primary margin is +/-0.02; +/-0.01 is prespecified sensitivity. Nonsignificance is not
   equivalence.
5. A condition-stability claim requires the same equivalence rule in leave-one-loss, budget, codec,
   and burst-profile holdouts with page-by-trace inference.
   This is an intersection-union decision: every prespecified holdout named by the claim must pass.
   Condition-wise intervals are otherwise reported without multiplicity adjustment and cannot be
   cherry-picked into a global stability statement.
   Structurally identical training distributions and one-class target validation/test cells are
   computed and disclosed, but they are ineligible to provide affirmative evidence for a broad
   stability claim. A failed equivalence test in such a cell still counts against stability.
6. Score-interface transfer uses identical oracle units and jointly resampled common validation
   page/trace support. Do not infer recognizer causality.

## 8. Metrics

Primary: ECE with 15 equal-width bins, Brier score, and Bernoulli NLL. NLL clips probabilities to
`[1e-12, 1 - 1e-12]`; tables must disclose that large NLL values may be dominated by clipping-boundary
predictions and must be interpreted with ECE and Brier.

Required secondary outputs: ECE with 10/20/30 bins, adaptive calibration error, descriptive maximum
calibration error, calibration intercept/slope, reliability diagrams with bin counts, tie-aware
AURC, tie-aware risk at 25/50/75/100% coverage, and coverage at target risks 0.05/0.10/0.20.
Calibration measures reliability, not discrimination.

## 9. Uncertainty

- Confirmatory intervals use at least 2,000 replicates.
- Each replicate resamples validation and test pages, refits the mapping, predicts resampled test
  pages, and recomputes the statistic.
- Channel claims resample pages then traces, retaining all rows in a selected page-trace cluster.
- Shared condition/interface validation supports are resampled jointly; cross-domain source and
  target validation pages are independent.
- Transfer differences are computed jointly on identical target rows.
- Region-level bootstrap is prohibited. Percentile intervals are not edited to contain the point.

## 10. Provenance

Every row records dataset/page/split, prediction and GT IDs, mode, actual codec implementation,
nominal and component bit counts, channel model/trace/loss, confidence interface, exact model
identity, source Git SHA and source/specification hashes, protocol version, and run ID. The source
fingerprint includes `src/`, `scripts/`, `paper/`, `pyproject.toml`, this protocol, and the active
evaluator configuration.

Before generation, archive independent Paddle and TrOCR GPU locks and snapshots; Python/OS/CUDA/
driver/Paddle/Torch/Transformers/Pillow/codec versions; successful role-specific GPU probes;
recursive Paddle model-directory hashes; exact Hugging Face revision; successful `pip check` in
each environment; the copied 40-hex Git identity; source/input hashes; and immutable OCR/page
manifests. The two score-interface environments must use identical Python, platform, NumPy, Pillow,
and codec-feature identities so their reconstructed inputs remain identical. Unknown or moving
model identities invalidate confirmatory output. A confirmatory bundle embeds both
pilot page manifests under `provenance/pilot_page_manifests/` and validates their hashes and page
identities against its exclusion metadata. JSON NaN/Infinity is prohibited.

## 11. Execution Checks

The protocol requires software tests in a clean environment and a pilot with ten pages per
split and dataset. Pilot checks cover interrupted runs, provenance, bit accounting, page and
trace pairing, split separation, unique ground-truth assignments and visual inspection.
Confirmatory generation uses a separate run identifier and excludes pilot pages. Corrections
use new identifiers to preserve the original observations.

## 12. Amendments

### 12.1 Implementation clarification, 2026-07-13 (before remote pilot)

Before any public-data v2 output was inspected, the implementation audit made explicit the three
IoU archives with 0.50 primary, isotonic as the primary mapping, recognition-only Paddle oracle
crops, and a strict no-annotation/no-synthetic OCR cache. These close ambiguities and do not respond
to protocol-v2 public-data outcomes.

### 12.2 Post-pilot implementation correction, 2026-07-16

The first public-data pilot exposed analysis defects without changing the frozen datasets,
conditions, labels, mappings, metrics, margins, or hypotheses. The corrected implementation:

- retains every matched page-condition-trace row and prohibits de-duplication based on OCR text,
  confidence, or correctness because those values do not establish reconstruction identity;
- restores page-by-trace resampling for every non-clean channel analysis;
- computes rather than suppresses one-class holdouts, while making them ineligible to provide
  affirmative evidence for broad equivalence;
- identifies structurally identical training distributions within each paired page-trace cluster,
  reports those comparisons, and prevents them from supporting a broad stability claim;
- enumerates holdout conditions from the complete validated Scope-B matrix, so a condition with
  zero matched Scope-A predictions is unevaluable rather than silently omitted;
- reports all operating conditions separately in addition to the pooled frozen-grid estimand; and
- restricts headline Scope B summaries to the primary WebP arm, with codec and burst arms reported
  separately.

These changes restore the estimands and inference already specified above. They are recorded after
pilot inspection, so all pilot-derived numerical results remain diagnostic and a new confirmatory
run must use the corrected committed source.

### 12.3 Pilot-confirmatory separation, 2026-07-16

The pilot exposed implementation defects and therefore cannot also contribute observations to the
confirmatory estimates. Confirmatory generation now requires the archived pilot page manifests and excludes every
pilot page by both page ID and image hash. The confirmatory manifest records the pilot-manifest
SHA-256 and excluded identities. The generation and validation checks reject missing,
changed, or overlapping exclusions. This amendment
strengthens independence without changing datasets, splits, outcomes, metrics, mappings, margins,
channel conditions, or hypotheses.

### 12.4 Tight-budget base feasibility, 2026-07-16

The pilot showed that quality reduction alone left the mandatory 512-pixel base over budget on five
FUNSD pages at 81,920 bits, making the frozen 40,960-bit confirmatory generation point non-executable. Before confirmatory generation,
the base fitter was corrected to use the frozen resolution-and-quality ladder specified in Section
6.1. A high-entropy 40,960-bit regression test requires a decodable base, exact accounting, and no
infeasibility. This is a feasibility correction, not an outcome-driven condition change; all frozen
budgets and comparisons remain in place.

### 12.5 Confirmatory provenance closure, 2026-07-16

Before confirmatory generation, the execution audit found that the pilot environment mixed a CUDA 12.4 PyTorch wheel
with CUDA 12.6 dependency packages and that source fingerprints omitted the governing protocol and
evaluator configuration. Confirmatory generation therefore requires clean dependency metadata, captures the copied
Git identity in every environment snapshot, hashes code plus governing specifications, embeds both
pilot exclusion manifests, and independently validates the complete matrix and all these identities.
PaddleOCR and TrOCR use separate runtime environments, as specified in Amendment 12.6.
This changes provenance enforcement only; it does not alter data, outcomes, conditions, metrics,
mappings, margins, or hypotheses.

### 12.6 Split Paddle/TrOCR runtime provenance, 2026-07-16

Dependency checks before confirmatory generation found incompatible requirements in the
selected packages: PaddlePaddle 3.3.1 requires
`nvidia-nccl-cu12==2.25.1`, while PyTorch 2.6 requires `2.21.5`. Confirmatory generation therefore uses independent
Paddle and TrOCR environments, each with a successful `pip check`, GPU probe, complete lock, and
environment snapshot. Main generation and Paddle oracle scoring share the Paddle environment;
TrOCR scoring archives its environment under `provenance/trocr/`. The validator requires identical
Python, platform, NumPy, Pillow, and codec features across both score environments. No experiment
output or confirmatory provenance existed when this correction was made; the failed preflight
reached dependency validation only. This is an execution/provenance correction and does not alter
data, conditions, labels, outcomes, models, metrics, mappings, margins, or hypotheses.

### 12.7 Positive-area coordinate scaling and streamed generation, 2026-07-16

The first `v2.2` confirmatory-generation attempt (`confirm-v2p2-20260716-01`) stopped on the first SROIE
arm before writing either dataset output. A valid narrow annotation box collapsed to zero width
when both endpoints were rounded independently after transmission downscaling. No confirmatory row
was persisted or inspected, and no numerical outcome was computed. Protocol `v2.3` therefore
preserves a minimum one-pixel extent after the existing nearest-integer coordinate scaling. The
same shared primitive is used for Scope A/B matching, region allocation, and oracle GT crops;
invalid source boxes still fail explicitly.

Generation writes one page per experimental arm at a time and publishes each dataset only
after it is complete. Regression tests compare the arm, page and condition order and the
`trace_seed + page_index*17` rule with batch execution. The geometry correction and streaming
change did not alter the datasets, page membership, conditions, labels, models, metrics,
mappings, margins, decision rules or hypotheses.
