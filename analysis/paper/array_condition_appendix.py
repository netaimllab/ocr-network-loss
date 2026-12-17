"""Render the complete primary condition grid from hash-verified frozen reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

REPORT_HASHES = {
    "gt_calibration_report.json":
        "0999452375a821a96e19263614e01531696a143302f05a3ca796c87eeb13baee",
    "gt_detection_report.json":
        "b306b2f150c1f5fe53c3237a42a62655cb93a543aa35fa05626289ea12610cf0",
}
DATASETS = {"funsd": 40, "sroie": 53}
MODES = {"full_page": "Full-page", "tiled": "Tiled", "base_crops": "Base plus crops"}
BUDGETS = (40960, 81920, 163840, 327680)
LOSSES = (0.0, 0.05, 0.1, 0.2)


def condition_key(mode: str, budget: int, loss: float) -> str:
    return f"primary|{mode}|webp|B={budget}|L={loss}"


def load_reports(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    loaded = []
    for name, expected in REPORT_HASHES.items():
        payload = (root / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"frozen report hash mismatch: {name}")
        loaded.append(json.loads(payload))
    return loaded[0], loaded[1]


def collect_rows(
    calibration: dict[str, Any], detection: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for dataset, total_pages in DATASETS.items():
        if detection[dataset]["analysis_split"] != "test":
            raise ValueError("detection support must be test-only")
        if detection[dataset]["primary_iou_threshold"] != 0.5:
            raise ValueError("detection support must use IoU 0.50")
        for mode in MODES:
            points = calibration["in_domain"][dataset][mode]["condition_points"]
            expected = {condition_key(mode, b, loss) for b in BUDGETS for loss in LOSSES}
            if set(points) - expected:
                raise ValueError(f"unexpected calibration condition in {dataset}/{mode}")
            for budget in BUDGETS:
                for loss in LOSSES:
                    key = condition_key(mode, budget, loss)
                    counts = detection[dataset]["per_condition"][key]
                    point = points.get(key)
                    matched = counts["n_matched"]
                    if counts["pages"] != total_pages:
                        raise ValueError(f"wrong test-page count: {dataset}/{key}")
                    if counts["page_condition_rows"] != 5 * total_pages:
                        raise ValueError(f"wrong trace support: {dataset}/{key}")
                    if matched + counts["n_missed_gt"] != counts["n_gt"]:
                        raise ValueError("ground-truth count identity failed")
                    if matched + counts["n_unmatched_predictions"] != counts["n_predictions"]:
                        raise ValueError("prediction count identity failed")
                    if (point is None) != (matched == 0):
                        raise ValueError(f"missing or spurious Scope A support: {dataset}/{key}")
                    if point is not None and (
                        point["n_rows"] != matched or not 0 < point["n_pages"] <= total_pages
                    ):
                        raise ValueError(f"Scope A/B support mismatch: {dataset}/{key}")
                    expected_precision = matched / counts["n_predictions"] if (
                        counts["n_predictions"]
                    ) else None
                    expected_recall = matched / counts["n_gt"]
                    for metric, expected_value in (
                        ("micro_precision", expected_precision), ("micro_recall", expected_recall)
                    ):
                        actual = counts[metric]
                        if expected_value is None:
                            if actual is not None:
                                raise ValueError("undefined precision must remain undefined")
                        elif actual is None or not math.isclose(actual, expected_value, abs_tol=1e-12):
                            raise ValueError(f"incorrect {metric}")
                    rows.append({
                        "dataset": dataset, "mode": mode, "budget": budget, "loss": loss,
                        "matched": matched, "pages": point["n_pages"] if point else 0,
                        "total_pages": total_pages, "point": point,
                        "precision": expected_precision, "recall": expected_recall,
                    })
    return rows


def number(value: float | None) -> str:
    if value is None:
        return "NA"
    if not math.isfinite(value):
        raise ValueError("non-finite table value")
    return f"{value:.3f}"


def render_row(row: dict[str, Any]) -> str:
    point = row["point"]
    if point is None:
        ece = brier = nll = "NA"
    else:
        calibrated = point["calibrated"]
        ece = "/".join(number(x["ece"]) for x in (
            point["raw"], calibrated["isotonic"], calibrated["platt"],
            calibrated["scalar_score_temperature"],
        ))
        brier = "/".join(number(x["brier"]) for x in (point["raw"], calibrated["isotonic"]))
        nll = "/".join(number(x["nll"]) for x in (point["raw"], calibrated["isotonic"]))
    pages = f"{row['pages']}/{row['total_pages']}"
    if 2 * row["pages"] < row["total_pages"]:
        pages += r"\(^{\dagger}\)"
    cells = [str(row["budget"] // 1024), f"{row['loss']:.2f}", str(row["matched"]), pages,
             ece, brier, nll, number(row["precision"]), number(row["recall"])]
    return " & ".join(cells) + r" \\"


def render_appendix(rows: list[dict[str, Any]]) -> str:
    text = [r"""\clearpage
\section{Condition-level calibration and detection}\label{condition-level-results}

\begingroup\footnotesize
Tables~\ref{tab:conditions-full_page}, \ref{tab:conditions-tiled}, and
\ref{tab:conditions-base_crops} describe every primary compressed condition. Validation-fitted,
dataset/mode-specific mappings are held fixed, not refitted per condition. Each row pools five
traces: \(n\) counts repeated matched observations, and \(p/N\) gives pages with matches over all
test pages. A dagger flags \(p<N/2\) without excluding the condition. Precision and recall include
zero-match pages at IoU 0.50; NA means undefined. ECE lists raw/isotonic/Platt/temperature values;
Brier and NLL list raw/isotonic pairs. Budgets are in kibibits (1 Kibit = 1,024 bits); loss denotes
Bernoulli packet-loss probability. Clean results appear in Tables~\ref{tab:calibration}
and~\ref{tab:detection}. All values are descriptive, rounded to three decimals.
\par\endgroup
"""]
    header = (r"Budget & Loss & \(n\) & \(p/N\) & "
              r"\shortstack{ECE\\Raw/Iso./Platt/Temp.} & "
              r"\shortstack{Brier\\Raw/Iso.} & \shortstack{NLL\\Raw/Iso.} & "
              r"Prec. & Recall \\")
    for index, (mode, title) in enumerate(MODES.items()):
        if index:
            text.append(r"\clearpage")
        text.extend([
            r"\begingroup",
            r"\renewcommand{\arraystretch}{0.95}",
            r"\AtBeginEnvironment{longtable}{\fontsize{9}{10.5}\selectfont}",
            r"\begin{longtable}{@{}rrrrrrrrr@{}}",
            rf"\caption{{{title} reconstruction: condition-level calibration and detection}}",
            rf"\label{{tab:conditions-{mode}}}\\",
            r"\toprule", header, r"\midrule", r"\endfirsthead",
            rf"\multicolumn{{9}}{{l}}{{\tablename\ \thetable\ continued: {title.lower()}}}\\",
            r"\toprule", header, r"\midrule", r"\endhead",
            r"\midrule\multicolumn{9}{r}{Continued on next page}\\\endfoot",
            r"\bottomrule\endlastfoot",
        ])
        for dataset in DATASETS:
            text.append(rf"\multicolumn{{9}}{{l}}{{\textbf{{{dataset.upper()}}}}}\\*")
            selected = [row for row in rows if row["dataset"] == dataset and row["mode"] == mode]
            text.extend(render_row(row) for row in selected)
            if dataset != "sroie":
                text.append(r"\midrule")
        text.extend([r"\end{longtable}", r"\endgroup"])
    return "\n".join(text) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render_appendix(collect_rows(*load_reports(args.analysis_dir)))
    if args.check:
        if args.output.read_text() != content:
            raise SystemExit("FAIL: condition appendix differs from frozen reports")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    print("PASS: 96 primary compressed conditions, including empty Scope A support")


if __name__ == "__main__":
    main()
