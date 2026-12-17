"""Reproduce condition tables and secondary metrics from numerical observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from docsemharq.calibration.reliability import calibration_fit_diagnostic
from docsemharq.experiments.manifests import sha256_file
from paper.array_condition_appendix import render_appendix
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import MODES, arrays, metrics
from paper.gt_calibration_report import CALIBRATORS, _fit_predict, _secondary_metrics


def secondary_metrics(scores, labels):
    scores, labels = list(scores), list(labels)
    if not scores:
        return {"status": "undefined", "reason": "no_matched_test_observations"}
    result = _secondary_metrics(scores, labels)
    fit = calibration_fit_diagnostic(scores, labels)
    result["calibration_fit_status"] = fit.status
    result["calibration_fit_reason"] = fit.reason
    values, outcomes = np.asarray(scores), np.asarray(labels)
    support = []
    edges = np.linspace(0., 1., 16)
    for i in range(15):
        mask = (values >= edges[i]) & ((values <= edges[i + 1]) if i == 14
                                      else (values < edges[i + 1]))
        if mask.any():
            support.append({"bin": i, "count": int(mask.sum()),
                            "gap": float(abs(values[mask].mean() - outcomes[mask].mean()))})
    result["mce_bin_support"] = support
    return {"status": "complete", **result}


def compute(projection):
    conditions, secondary = [], {}
    for ds in ("funsd", "sroie"):
        rows = load_rows(projection, ds, "samples", matched_only=True, primary_only=True)
        detection = load_rows(projection, ds, "detection", primary_only=True)
        for mode in MODES:
            train = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "val"]
            test = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "test"]
            x, y = arrays(test)
            predictions = {k: np.asarray(_fit_predict(f, train, test)) for k, f in CALIBRATORS.items()}
            secondary[f"{ds}/{mode}"] = {
                "validation_rows": len(train), "test_rows": len(test),
                "scores": {name: secondary_metrics(p.tolist(), y.astype(int).tolist())
                           for name, p in {"raw": x, **predictions}.items()},
            }
            if mode == "clean":
                continue
            groups = defaultdict(list)
            for i, row in enumerate(test):
                groups[(row["nominal_budget_bits"], row["loss_rate"])].append(i)
            for budget in (40960, 81920, 163840, 327680):
                for loss in (0., .05, .1, .2):
                    ids = groups[(budget, loss)]
                    det = [r for r in detection if r["split"] == "test"
                           and r["reconstruction_mode"] == mode
                           and r["nominal_budget_bits"] == budget and r["loss_rate"] == loss]
                    gt, pred, matched = (sum(r[k] for r in det) for k in ("n_gt", "n_predictions", "n_matched"))
                    if matched != len(ids):
                        raise ValueError("condition support differs")
                    conditions.append({
                        "dataset": ds, "mode": mode, "budget": budget, "loss": loss,
                        "matched": matched, "pages": len({test[i]["image_id"] for i in ids}),
                        "total_pages": 53 if ds == "sroie" else 40,
                        "point": {"raw": metrics(x[ids], y[ids]), "calibrated": {
                            k: metrics(p[ids], y[ids]) for k, p in predictions.items()}} if ids else None,
                        "precision": matched / pred if pred else None, "recall": matched / gt,
                    })
    return {"status": "complete", "conditions": conditions, "secondary": secondary,
            "secondary_method": {"version": "tie-preserving-ace-stable-logistic-v2",
                "ace": "15 quantile bins; move boundaries right to the end of ties; merge duplicates",
                "logistic": "mean log loss; analytic derivatives; gradient and Newton-step checks"}}


def secondary_table(report):
    text = [r"\clearpage", r"\section{Secondary calibration and selection metrics}\label{secondary-results}",
            r"Table~\ref{tab:secondary} reports descriptive test metrics for raw scores and isotonic mappings.",
            r"ACE uses up to 15 quantile bins, retaining equal scores in one bin; bin sizes can differ.",
            r"MCE uses 15 equal-width bins. AURC averages accepted risk over all ranks,",
            r"using expected random ordering within tied scores. Coverage is the largest complete-score-block",
            r"fraction with empirical test risk at most 0.05, 0.10, or 0.20; it is not a validation-selected policy.",
            r"The logistic calibration intercept and slope use logits of confidence values clipped to $[10^{-6},1-10^{-6}]$.",
            r"All displayed fits have finite, numerically verified solutions. These summaries are descriptive.",
            r"The isotonic MCE maxima for SROIE clean and FUNSD base plus crops each come from one observation;",
            r"the SROIE base-plus-crops maximum comes from two. Such sparse-bin maxima require caution.",
            r"\begingroup\footnotesize\setlength{\tabcolsep}{3pt}",
            r"\begin{longtable}{@{}llrrrrrr@{}}",
            r"\caption{Secondary metrics on matched test observations}\label{tab:secondary}\\",
            r"\toprule Mode & Score & ACE & MCE & Intercept & Slope & AURC & \shortstack{Coverage\\0.05/0.10/0.20}\\\midrule\endfirsthead",
            r"\toprule Mode & Score & ACE & MCE & Intercept & Slope & AURC & Coverage\\\midrule\endhead",
            r"\bottomrule\endlastfoot"]
    def num(value):
        return "NA" if value is None else f"${value:.3f}$"
    for ds in ("sroie", "funsd"):
        text.append(rf"\multicolumn{{8}}{{l}}{{\textbf{{{ds.upper()}}}}}\\*")
        for mode in MODES:
            for name in ("raw", "isotonic"):
                row = report["secondary"][f"{ds}/{mode}"]["scores"][name]
                vals = [row["ace"], row["mce"], row["calibration_intercept_slope"]["intercept"],
                        row["calibration_intercept_slope"]["slope"], row["aurc"]]
                label = mode.replace("base_crops", "Base + crops").replace("_", " ").capitalize()
                text.append(" & ".join([label, "Raw" if name == "raw" else "Iso.", *map(num, vals),
                            "/".join(num(v["coverage"]) for v in row["coverage_at_target_risk"])]) + r" \\")
    return "\n".join([*text, r"\end{longtable}\endgroup"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = compute(args.projection)
    report["projection_manifest_sha256"] = sha256_file(args.projection / "manifest.json")
    report["script_sha256"] = sha256_file(Path(__file__))
    (args.output / "tables.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    (args.output / "condition_results.tex").write_text(render_appendix(report["conditions"]))
    (args.output / "secondary_results.tex").write_text(secondary_table(report))
    print("96 condition rows and 32 secondary-metric summaries generated")


if __name__ == "__main__":
    main()
