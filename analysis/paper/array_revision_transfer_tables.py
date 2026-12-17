"""Render absolute transfer scores and calibration support from numerical diagnostics."""

import argparse
import json
from pathlib import Path


def render(diagnostics):
    rows = []
    for family in ("cross_domain", "score_interface"):
        for key, row in sorted(diagnostics[family].items()):
            if row["status"] != "complete":
                continue
            direction, mode = key.split("/")
            labels = {"sroie": "S", "funsd": "F", "paddle": "P", "trocr": "T"}
            source, target = direction.split("_to_")
            label = labels[source] + r"$\to$" + labels[target]
            mode = mode.replace("base_crops", "Base+crops").replace("_", " ").capitalize()
            rows.append((label, mode, row))
    text = [r"\clearpage\section{Transfer scores and fitting support}\label{transfer-support-results}",
            r"S and F denote SROIE and FUNSD; P and T denote PaddleOCR and TrOCR on identical SROIE oracle crops.",
            r"Tables~\ref{tab:transfer-absolute} and~\ref{tab:transfer-support} use the same target test observations",
            r"for cross-fitted and target-fitted mappings. Metric pairs list cross/target values; their difference",
            r"is cross minus target. Out-of-range percentages refer to target test scores outside the source",
            r"validation score range. Support counts follow any paired-cluster alignment and count repeated matched",
            r"observations, not independent samples. Correctness percentages describe validation labels.",
            r"\begingroup\footnotesize\setlength{\tabcolsep}{4pt}",
            r"\begin{longtable}{@{}llrrrr@{}}",
            r"\caption{Absolute primary isotonic transfer metrics}\label{tab:transfer-absolute}\\",
            r"\toprule Direction & Mode & ECE & Brier & NLL & \shortstack{Out of\\range (\%)}\\\midrule\endfirsthead",
            r"\toprule Direction & Mode & ECE & Brier & NLL & Out (\%)\\\midrule\endhead\bottomrule\endlastfoot"]
    for label, mode, row in rows:
        vals = [f"{row['cross_metrics'][m]:.4f}/{row['target_fitted_metrics'][m]:.4f}" for m in ("ece", "brier", "nll")]
        text.append(" & ".join([label, mode, *vals, f"{100*row['target_outside_source_range']:.2f}"]) + r" \\")
    text += [r"\end{longtable}\endgroup", r"\begingroup\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\begin{longtable}{@{}llrrrrr@{}}",
             r"\caption{Matched fitting support for primary transfer comparisons}\label{tab:transfer-support}\\",
             r"\toprule Direction & Mode & \shortstack{Source\\rows} & \shortstack{Source\\correct (\%)} & \shortstack{Target\\rows} & \shortstack{Target\\correct (\%)} & \shortstack{Target\\test rows}\\\midrule\endfirsthead",
             r"\toprule Direction & Mode & Source rows & Correct (\%) & Target rows & Correct (\%) & Test rows\\\midrule\endhead\bottomrule\endlastfoot"]
    for label, mode, row in rows:
        source, target = (row["support_after"][k] for k in ("source_validation", "target_validation"))
        vals = [str(source["rows"]), f"{100*source['positives']/source['rows']:.1f}",
                str(target["rows"]), f"{100*target['positives']/target['rows']:.1f}",
                str(row["support_before"]["target_test"]["rows"])]
        text.append(" & ".join([label, mode, *vals]) + r" \\")
    return "\n".join([*text, r"\end{longtable}\endgroup"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(render(json.loads(args.evidence.read_text())["transfer_diagnostics"]))


if __name__ == "__main__":
    main()
