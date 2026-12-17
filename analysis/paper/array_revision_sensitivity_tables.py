"""Render matching-threshold calibration and secondary domain-transfer tables."""

import argparse
import json
from pathlib import Path

from paper.array_revision_diagnostics import MODES

LABELS = {"clean": "clean", "full_page": "full page", "tiled": "tiled", "base_crops": "base plus crops"}


def render_iou(report):
    if report["status"] != "complete" or len(report["cells"]) != 16:
        raise ValueError("Expected 16 matching-threshold calibration cells")
    lines = [r"\section{Matching-threshold calibration sensitivity}\label{iou-calibration-results}",
             r"Tables~\ref{tab:iou-calibration-03} and~\ref{tab:iou-calibration-07} report descriptive",
             "point estimates after repeating one-to-one matching and validation-only isotonic fitting",
             "at each IoU threshold. Each metric cell gives raw / isotonic values. Counts are matched",
             "validation / test observations pooled within reconstruction mode; they are not independent",
             "sample sizes. No confidence intervals or new inferential claims are assigned to this sensitivity.", ""]
    for threshold, suffix in ((.3, "03"), (.7, "07")):
        lines.extend([r"\begin{longtable}{@{}llrrrr@{}}",
                      rf"\caption{{Calibration at IoU {threshold:.2f}: raw / isotonic point estimates}}",
                      rf"\label{{tab:iou-calibration-{suffix}}}\\",
                      r"\toprule Dataset & Mode & Val./test rows & ECE & Brier & NLL \\ \midrule",
                      r"\endfirsthead",
                      r"\toprule Dataset & Mode & Val./test rows & ECE & Brier & NLL \\ \midrule",
                      r"\endhead\bottomrule\endlastfoot"])
        for dataset in ("sroie", "funsd"):
            for mode in MODES:
                cell = report["cells"][f"{dataset}/{threshold}/{mode}"]
                values = [f"{cell['raw'][m]:.4f} / {cell['isotonic'][m]:.4f}" for m in ("ece", "brier", "nll")]
                lines.append(f"{dataset.upper()} & {LABELS[mode]} & {cell['validation_rows']:,} / "
                             f"{cell['test_rows']:,} & " + " & ".join(values) + r" \\")
        lines.extend([r"\end{longtable}", ""])
    return "\n".join(lines) + "\n"


def render_domain(report):
    if report["status"] != "complete" or len(report["contrasts"]) != 16:
        raise ValueError("Expected 16 secondary domain comparisons")
    lines = [r"\section{Secondary cross-domain calibration}\label{secondary-domain-results}",
             r"Tables~\ref{tab:domain-platt} and~\ref{tab:domain-temperature} compare source-fitted and",
             "target-fitted mappings of the same type on identical target-test observations. Source and",
             "target validation pages are resampled independently in 2,000 nested page and page--trace",
             "replicates. S denotes SROIE and F denotes FUNSD. The ECE difference is cross-fit minus",
             "target-fit; its unadjusted 90\\% interval determines the interpretation at each margin.",
             "E denotes equivalent, N supported non-equivalence, and I inconclusive. Isotonic remains",
             "the primary mapping; these comparisons complete the secondary domain-transfer reporting.", ""]
    for method, label in (("platt", "Platt"), ("temperature", "Scalar-score temperature")):
        lines.extend([r"\begin{longtable}{@{}llrr>{\raggedright\arraybackslash}p{0.25\linewidth}cc@{}}",
                      rf"\caption{{{label} cross-domain ECE and paired differences}}\label{{tab:domain-{method}}}\\",
                      r"\toprule Transfer & Mode & Cross & Target & Difference [90\% CI] & $\pm.02$ & $\pm.01$ \\ \midrule",
                      r"\endfirsthead",
                      r"\toprule Transfer & Mode & Cross & Target & Difference [90\% CI] & $\pm.02$ & $\pm.01$ \\ \midrule",
                      r"\endhead\bottomrule\endlastfoot"])
        for direction, symbol in (("sroie_to_funsd", r"S$\to$F"), ("funsd_to_sroie", r"F$\to$S")):
            for mode in MODES:
                cell = report["contrasts"][f"{direction}/{mode}/{method}"]
                if cell["n_boot_valid"] != 2000:
                    raise ValueError("Incomplete domain bootstrap")
                metric = cell["metrics"]["ece"]
                delta = metric["delta"]
                lo, hi = delta["ci90"]
                interpretations = [{"equivalent": "E", "non_equivalent": "N", "inconclusive": "I"}
                                   [cell["inference"][str(m)]] for m in (.02, .01)]
                lines.append(f"{symbol} & {LABELS[mode]} & {metric['left']['point']:.4f} & "
                             f"{metric['right']['point']:.4f} & "
                             rf"\({delta['point']:.4f}\) \newline \([{lo:.4f}, {hi:.4f}]\) & "
                             + " & ".join(interpretations) + r" \\[2pt]")
        lines.extend([r"\end{longtable}", ""])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iou", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new directory")
    args.output.mkdir(parents=True)
    (args.output / "iou_calibration_results.tex").write_text(render_iou(json.loads(args.iou.read_text())))
    (args.output / "secondary_domain_results.tex").write_text(render_domain(json.loads(args.domain.read_text())))


if __name__ == "__main__":
    main()
