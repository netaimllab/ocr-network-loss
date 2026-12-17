# OCR confidence calibration under image compression and packet loss

This repository accompanies **A Detection-Aware Study of Optical Character Recognition Confidence
Calibration Under Image Compression and Packet Loss**, accepted for publication in *Array*.

**Authors:** Lalfakzuala and Lalhruaizela Chhangte, Department of Computer Science and
Engineering, National Institute of Technology Mizoram, India.

The analysis starts from optical character recognition (OCR) scores, correctness labels and
detection counts for 106 SROIE receipt pages and 60 FUNSD form pages. It does not require a GPU.
The [data dictionary](DATA_DICTIONARY.md) explains the fields and coded page identifiers.
The records do not contain document images, transcriptions or box coordinates.

Use the commands below to refit the calibration mappings and repeat the statistical analyses.
They do not rerun OCR or derive correctness labels from the documents.
See [What can be reproduced](#what-can-be-reproduced) for the results supplied as aggregates.

## Read the results

After downloading the repository, open `results/index.html` in a browser for a summary.
ECE means expected calibration error, NLL means negative log-likelihood, and IoU means
intersection over union. The `results/` directory contains the following files:

- `evidence.json`: full-precision results for the primary analyses and sensitivity checks.
- `reference_comparisons.json` and `extended_reference.json`: reference results for the
  primary and extended reproduction commands.

- `condition_points.json`: summaries for 96 compressed conditions.
- `comparator_intervals.json`: 16 Platt/temperature-versus-raw contrasts, including 48 paired
  ECE, Brier and NLL intervals with validation refitting.
- `secondary_metrics.json`: adaptive calibration error (ACE), maximum calibration error (MCE),
  calibration intercept and slope, area under the risk-coverage curve (AURC), and coverage at
  target risks. All 32 logistic diagnostic fits are finite. ACE keeps tied scores together;
  MCE includes the number of observations in each bin.
- `codec_budget_diagnostic.json` and `codec_resolution_diagnostic.json`: the codec sample,
  its selection rule, encoded bit costs and tile scales.
- `secondary_interface_comparisons.json`: 12 Platt and scalar-temperature interface comparisons
  retained from the original analysis. Their oracle-crop inputs are unchanged.
- `iou_calibration.json` and `domain_comparators.json`: calibration at the two alternative
  matching thresholds and secondary cross-domain comparisons.

## Reproduce the article results

[Install the dependencies](#install) first. Then choose a command from the table. Run the commands from
the repository root unless a section specifies a different directory.

| Article results | Command or instructions |
| --- | --- |
| Tables 2 to 4: primary isotonic comparisons and transfer intervals | `.venv/bin/python reproduce.py` |
| Table 2: raw confidence and all three calibration mappings | `.venv/bin/python reproduce_extended.py --task points` |
| Section 4.2: paired comparisons | `.venv/bin/python reproduce_extended.py --task paired` |
| Table 5: detection counts | [Detection counts](#detection-counts) |
| Appendices A and B: condition and secondary results; Appendix C: transfer tables from supplied diagnostics | `.venv/bin/python reproduce_tables.py` |
| Appendix D: comparator intervals | `.venv/bin/python reproduce_comparators.py` |
| Appendices E and F: matching and domain sensitivities | `.venv/bin/python reproduce_sensitivities.py` |
| Figures 2 to 7 | [Reproduce tables and figures](#reproduce-tables-and-figures) |

## Install

The numerical analysis uses Python 3.12 and needs no GPU or OCR checkpoint.
The requirements file also includes the tools used to test and check the code.
From the repository root on macOS or Linux, run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
.venv/bin/python verify_package.py
```

The last command verifies the files listed in `package_manifest.json`, not the scientific
results. Run the analysis commands with a fresh output directory. They do not overwrite
existing results. The examples use a Unix shell. The separate generation driver uses Unix
file locking and is intended for Linux.

## Reproduce the primary analyses

Run from the repository root:

```bash
.venv/bin/python reproduce.py
```

This runs 8 isotonic-versus-raw comparisons, 8 cross-domain transfers, 72 condition holdouts and
6 isotonic score-interface transfers. Each evaluable comparison uses 2,000 bootstrap replicates.
The eight improvement comparisons each include ECE, Brier score and NLL, giving 24 paired metric
differences. One of the 72 holdouts is unevaluable and remains in the output.
To obtain the 60 holdouts in Table 3, exclude the 12 codec comparisons from
`holdouts.json`. This exclusion was made after analysis. The full results remain available.

Results go to `reproduced/primary/`. To run one task, use `--task in_domain`, `cross_domain`,
`holdouts` or `score_interface`; its output goes to a task-named directory. Existing outputs are
not overwritten. For a repeat run, use a fresh path, for example:

```bash
.venv/bin/python reproduce.py --output reproduced/primary-run2
```

The comparison allows absolute error `1e-12` and relative error `1e-10` for floating-point values.
Input hashes, counts, missing values and inference classes must match exactly. Interval signs
and equivalence-boundary decisions must also match, even when the numerical difference is small.

## Reproduce matching and domain sensitivities

Run from the repository root:

```bash
.venv/bin/python reproduce_sensitivities.py
```

This checks 16 descriptive calibration cells at IoU 0.30 and 0.70 and 16 secondary
Platt/temperature domain-transfer comparisons. Each domain comparison uses 2,000 nested
bootstrap replicates with validation refitting. The command checks the results against
`results/iou_calibration.json` and `results/domain_comparators.json` and writes the four
tables used in Appendices E and F to `reproduced/sensitivities/tables/`. Counts and interval
classifications must match exactly; numerical values use the documented comparison tolerances.
Use `--output` with a new directory to repeat the calculation.

## Reproduce comparator intervals

Run from the repository root:

```bash
.venv/bin/python reproduce_comparators.py
```

This runs 16 Platt/temperature-versus-raw contrasts, each with 2,000 validation-refitted
bootstrap replicates. It checks all 48 metric intervals against the supplied reference and
writes the two comparator tables used in Appendix D to `reproduced/comparators/`.
Use `--output` with a new directory to repeat the calculation. Existing outputs are not overwritten.

## Reproduce comparator and paired results

Run from the repository root:

```bash
.venv/bin/python reproduce_extended.py --task points
.venv/bin/python reproduce_extended.py --task paired
.venv/bin/python reproduce_extended.py --task paired --omit-trace 20260101
```

`points` reproduces eight dataset-by-mode cells for isotonic, Platt and scalar-score temperature
calibration. It also reproduces 10/15/20/30-bin ECE, alternative correctness thresholds and
reliability diagrams. `paired` reproduces 96 clean-versus-compressed comparisons, including the
unevaluable condition. Repeat the omission command for `20260108`, `20260115`, `20260122` and
`20260129` to check the other four trace omissions.

Each command compares its results with the supplied reference and writes a verification record.
Primary and extended tasks can run in either order. Use `--output` with a fresh directory to repeat
a task, for example `--output reproduced/points-run2`.

## Run sensitivity analyses

From the repository root, unpack the oracle-crop records before running the direct analysis
commands. This step also verifies any previously unpacked files.

```bash
.venv/bin/python prepare_data.py
cd analysis
```

For example, to omit the first trace from the condition holdouts:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src ../.venv/bin/python -m paper.array_revision_bootstrap \
  --projection ../data/projection --task holdouts --design page_trace \
  --omit-trace 20260101 --n-boot 2000 --seed 20261116 \
  --output ../sensitivity/holdouts_omit_20260101.json
```

Repeat for the other four trace seeds, using different output names. All four primary tasks
support `--design page_only`, which resamples whole pages with their observed traces.
Cross-domain transfer also supports `--design linked_seed_product`. Score-interface transfer
requires `--parent ../data/oracle`. For a whole-page or linked-seed analysis, remove
`--omit-trace 20260101` so that all five traces are included.

To calculate pooling, fitting-support, score-clipping and selective-acceptance diagnostics:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src ../.venv/bin/python -m paper.array_revision_diagnostics \
  --projection ../data/projection --parent ../data/oracle \
  --output ../sensitivity/diagnostics.json
```

These commands write results but do not compare them automatically. Compare the bootstrap
contrasts with `sensitivities` in `results/evidence.json`. The same file contains pooling,
acceptance and transfer summaries. Risk-coverage curves are in `results/figure_inputs.json`.
Return to the repository root with `cd ..` before continuing.

## Detection counts

To reproduce Table 5 at IoU 0.50, sum the detection counts over test pages before computing
precision, recall and F1. Keep the clean anchor separate from the compressed WebP grid.

```bash
.venv/bin/python - <<'PY'
import pandas as pd

for dataset in ("sroie", "funsd"):
    rows = pd.read_parquet(f"data/projection/{dataset}_detection.parquet")
    test = rows[(rows.split == "test") & (rows.experiment_arm == "primary")]
    for name, clean in (("clean", True), ("compressed", False)):
        group = test[(test.reconstruction_mode == "clean") == clean]
        tp = group.n_matched.sum()
        fn = group.n_missed_gt.sum()
        fp = group.n_unmatched_predictions.sum()
        print(dataset, name, f"precision={tp/(tp+fp):.4f}", f"recall={tp/(tp+fn):.4f}",
              f"F1={2*tp/(2*tp+fn+fp):.4f}", f"matched={tp}", f"missed={fn}",
              f"unmatched={fp}", f"pages={group.image_id.nunique()}")
PY
```

## Reproduce tables and figures

From the repository root:

```bash
.venv/bin/python reproduce_tables.py
```

This recomputes 96 condition rows and 32 secondary-metric summaries from observations, checks
them against the references, and writes LaTeX tables to `reproduced/tables/`. It also renders
transfer tables from the supplied diagnostics. Coverage at a target risk is calculated from
test observations; it is not an operational threshold selected on validation data.

To render the six numerical figures, start at the repository root:

```bash
cd analysis
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src ../.venv/bin/python -m paper.array_revision_figures \
  --package .. --output ../reproduced/figures
cd ..
```

This command recomputes condition points and uses the supplied bootstrap, reliability,
three-IoU detection and risk-coverage summaries in `results/figure_inputs.json`. The commands
above reproduce the underlying calibration analyses. The conceptual diagram contains no
empirical plot data and is provided with the manuscript source, not generated here.
For repeat runs, use fresh paths such as `reproduced/tables-run2` and `../reproduced/figures-run2`.

## Run tests

From the repository root:

```bash
.venv/bin/python -m pytest -q
```

Run reconstruction tests separately so they import the generation source:

```bash
cd generation
PYTHONPATH=src:. ../.venv/bin/python -m pytest -q -c /dev/null -p no:cacheprovider tests
cd ..
```

Tests check code behavior. They do not replace numerical reproduction.

## What can be reproduced

Detection results at IoU 0.30 and 0.70, channel telemetry and CLEval character-level results
are supplied as aggregates.
Recomputing those results requires the original benchmark images, annotations, telemetry and
model checkpoints. The primary reproduction command covers six isotonic interface comparisons,
not the 12 retained secondary interface comparisons.

`analysis/` contains analysis code. `generation/` contains reconstruction code, geometry tests
and TrOCR scoring code. The generation driver also needs the original generation manifests
and benchmark/model inputs; it does not download or prepare those inputs. The driver is
byte-identical to its frozen execution source because its integrity check includes its own hash.
The original source snapshot is not included, so this driver is provided for inspection,
not as a standalone way to regenerate the OCR observations.
`generation/geometry.patch` records the crop-placement change against the original generation
source. That change is already included in this distribution; do not apply the patch to it again.
`protocol/requirements-*.txt` records the executed Linux GPU environments, not portable
installation instructions. Paddle and TrOCR use separate environments and the CUDA package
indexes in `protocol/runtime_environment.json`. Use `requirements-analysis.txt` for numerical
reproduction.

## Methods and provenance

`protocol/generation_protocol.md` retains the scientific settings and dated amendments from
the pre-generation protocol. Administrative instructions are omitted. Later corrections and
reporting additions are described in `protocol/revision_methods.md`.
`protocol/analysis_correction_history.json` records the July 2026 correction.

`package_manifest.json` lists the files and their SHA-256 hashes.
`provenance/source_records.json` links scientific code to reference source hashes and describes
implementation changes. Those reference sources are retained separately; they are not included
here. The abridged protocol and edited evidence export do not reconstruct those originals.

Reconstruction code is restricted to the study's zero-retransmission setting. Historical
region-of-interest defaults remain in the source, but the executed driver explicitly sets
the base fraction to 0.45 and base size to 512 pixels. The evidence export records its historical
exporter; the distributed exporter includes later validation checks. The source records
describe that difference.

SROIE, FUNSD and model checkpoints remain under their original terms. This repository does
not grant rights to third-party materials.
