"""Render paired calibrator-versus-raw intervals from their numerical results."""

import argparse
import json
from pathlib import Path

from paper.array_revision_diagnostics import MODES


def render(report):
    if report["status"] != "complete" or len(report["contrasts"]) != 16:
        raise ValueError("Expected all 16 completed comparator contrasts")
    text = [r"\section{Comparator improvement intervals}\label{comparator-intervals}",
            "Tables~\\ref{tab:platt-intervals} and~\\ref{tab:temperature-intervals} report paired",
            "calibrator-minus-raw differences on identical test observations. Each 95\\% interval uses",
            "2,000 validation-refitted page and page--trace bootstrap replicates. Negative differences",
            "favor calibration. Intervals are unadjusted; these are not comparisons between calibrators.", ""]
    for method, label in (("platt", "Platt"), ("temperature", "Scalar-score temperature")):
        if method == "temperature":
            text.append(r"\clearpage")
        text.extend([
            r"\begin{longtable}{@{}ll*{3}{>{\raggedright\arraybackslash}p{0.22\linewidth}}@{}}",
            rf"\caption{{{label}-minus-raw metric differences with 95\% intervals}}",
            rf"\label{{tab:{method}-intervals}}\\",
            r"\toprule Dataset & Mode & ECE & Brier & NLL \\ \midrule",
            r"\endfirsthead",
            r"\toprule Dataset & Mode & ECE & Brier & NLL \\ \midrule",
            r"\endhead",
            r"\bottomrule\endlastfoot",
        ])
        for dataset in ("sroie", "funsd"):
            for mode in MODES:
                result = report["contrasts"][f"{dataset}/{mode}/{method}"]
                if result["n_boot_valid"] != 2000:
                    raise ValueError("Incomplete comparator bootstrap")
                values = []
                for metric in ("ece", "brier", "nll"):
                    delta = result["metrics"][metric]["delta"]
                    lo, hi = delta["ci95"]
                    values.append(rf"\({delta['point']:.4f}\) \newline \([{lo:.4f}, {hi:.4f}]\)")
                mode_label = {"clean": "clean", "full_page": "full page", "tiled": "tiled",
                              "base_crops": r"\shortstack[l]{base plus\\crops}"}[mode]
                text.append(dataset.upper() + " & " + mode_label + " & " + " & ".join(values) + r" \\[1pt]")
        text.extend([r"\end{longtable}", ""])
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new output filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(json.loads(args.input.read_text())))


if __name__ == "__main__":
    main()
