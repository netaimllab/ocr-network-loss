"""Combine analysis results into aggregate tables and a readable results page."""

import argparse
from collections import Counter, defaultdict
import html
import json
from pathlib import Path

from docsemharq.experiments.manifests import sha256_file

PRIMARY = {
    "in_domain": "03_in_domain_page_trace_omit_None.json",
    "cross_domain": "04_cross_domain_page_trace_omit_None.json",
    "holdouts": "05_holdouts_page_trace_omit_None.json",
    "score_interface": "06_score_interface_page_trace_omit_None.json",
}
METRICS = ("ece", "brier", "nll")


def public_diagnostic(value):
    if isinstance(value, dict):
        return {
            k: public_diagnostic(v)
            for k, v in value.items()
            if k not in {"page_ids", "inputs", "path", "private_page_identifiers"}
        }
    if isinstance(value, list):
        return [public_diagnostic(v) for v in value]
    return value


def inference_counts(contrasts, margin="0.02", retained=False):
    if any("all_three_improve" in value for value in contrasts.values()):
        raise ValueError("improvement analyses do not test transfer equivalence")
    for key, value in contrasts.items():
        if (value.get("positive_equivalence_eligible") is False
                and "equivalent" in value.get("inference", {}).values()):
            raise ValueError(f"ineligible comparison classified as equivalent: {key}")
    return dict(
        Counter(
            v.get("inference", {}).get(margin, "unevaluable")
            for k, v in contrasts.items()
            if not retained or k.split("/")[1] != "codec"
        )
    )


def sensitivity_counts(task, contrasts):
    improvement = task == "in_domain"
    return {
        "all_three_improve": sum(x["all_three_improve"] for x in contrasts.values())
        if improvement else None,
        "inference_0.02": None if improvement else inference_counts(contrasts),
        "retained_0.02": inference_counts(contrasts, retained=True)
        if task == "holdouts" else None,
    }


def verify_contrasts(report, expected):
    if report["status"] != "complete" or len(report["contrasts"]) != expected:
        raise ValueError("incomplete inference grid")
    for key, value in report["contrasts"].items():
        if value["status"] == "unevaluable":
            if not value.get("reason"):
                raise ValueError("unevaluable comparison without a reason")
            continue
        if (
            value["status"] != "complete"
            or value["n_boot_valid"] != 2000
            or value["empty_support_replicates"] != 0
        ):
            raise ValueError(f"incomplete bootstrap: {key}")
        for metric in METRICS:
            data = value["metrics"][metric]
            if abs(data["left"]["point"] - data["right"]["point"] - data["delta"]["point"]) > 1e-12:
                raise ValueError(f"paired point identity failed: {key}/{metric}")


def contrast_rows(contrasts):
    rows = []
    for name, item in contrasts.items():
        if item["status"] != "complete":
            rows.append({"contrast": name, "status": item["status"], "reason": item["reason"]})
            continue
        for metric in METRICS:
            values = item["metrics"][metric]
            rows.append(
                {
                    "contrast": name,
                    "metric": metric,
                    "left": values["left"]["point"],
                    "right": values["right"]["point"],
                    "delta": values["delta"]["point"],
                    "ci90": values["delta"]["ci90"],
                    "ci95": values["delta"]["ci95"],
                    "ece_inference_0.02": item.get("inference", {}).get("0.02"),
                    "ece_inference_0.01": item.get("inference", {}).get("0.01"),
                    "positive_equivalence_eligible": item.get("positive_equivalence_eligible"),
                    "valid_replicates": item["n_boot_valid"],
                    "one_class_fits": item["one_class_fits"],
                }
            )
    return rows


def segmentation_summary(cases):
    groups = defaultdict(list)
    for case in cases:
        for level, result in case["cleval"].items():
            groups[(case["dataset"], case["key"][1], level)].append(
                (case["one_to_one"], result["stats"])
            )
    summary = []
    for (dataset, mode, level), rows in sorted(groups.items()):
        gt = sum(x["n_gt"] for x, _ in rows)
        item = {
            "dataset": dataset,
            "mode": mode,
            "annotation_units": level,
            "cases": len(rows),
            "annotation_exposures": gt,
            "one_to_one_recall": sum(x["n_matched"] for x, _ in rows) / gt,
            "one_to_one_correct_annotation_fraction": sum(x["n_correct_matched"] for x, _ in rows)
            / gt,
        }
        for task in ("det", "e2e"):
            s = {
                k: sum(x[task][k] for _, x in rows)
                for k in (
                    "num_char_gt",
                    "num_char_det",
                    "num_char_tp_recall",
                    "num_char_tp_precision",
                    "gran_score_recall",
                    "gran_score_precision",
                )
            }
            item[task] = {
                **s,
                "recall": max(0, s["num_char_tp_recall"] - s["gran_score_recall"])
                / s["num_char_gt"],
                "precision": max(0, s["num_char_tp_precision"] - s["gran_score_precision"])
                / s["num_char_det"]
                if s["num_char_det"]
                else None,
                "unpenalized_character_recall": s["num_char_tp_recall"] / s["num_char_gt"],
            }
        summary.append(item)
    return summary


def table(title, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))

    def cell(value):
        return html.escape(
            json.dumps(value, ensure_ascii=True)
            if isinstance(value, (dict, list))
            else f"{value:.6g}"
            if isinstance(value, float)
            else str(value)
        )

    return (
        f"<h2>{html.escape(title)}</h2><div class='table'><table><thead><tr>"
        + "".join(f"<th>{html.escape(k)}</th>" for k in fields)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{cell(row.get(k, ''))}</td>" for k in fields) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {}

    def read(relative):
        path = args.root / relative
        inputs[relative] = sha256_file(path)
        data = json.loads(path.read_text())
        if data.get("status") != "complete":
            raise ValueError(f"not complete: {relative}")
        return data

    projection = read("corrected_projection_v1/manifest.json")
    projection_hash = inputs["corrected_projection_v1/manifest.json"]
    reports = {task: read("corrected_analysis_v1/" + name) for task, name in PRIMARY.items()}
    diag = read("corrected_analysis_v1/diagnostics.json")
    deps = read("corrected_manuscript_dependencies_v1.json")
    legacy = read("legacy_diagnostics_v2.json")
    channel = read("attained_channel_v2.json")
    cleval = read("cleval_all_test_v2/case_results.json")
    sample = read("cleval_sample_v2/case_results.json")
    if (
        len(cleval["cases"]) != 22413
        or len(sample["cases"]) != 1464
        or channel["exposures"] != 49800
    ):
        raise ValueError("unexpected evaluation grid")
    for task, n in (
        ("in_domain", 8),
        ("cross_domain", 8),
        ("holdouts", 72),
        ("score_interface", 6),
    ):
        verify_contrasts(reports[task], n)
    for report in [*reports.values(), diag, deps, cleval, sample, channel]:
        if (
            report.get("projection_manifest_sha256", report.get("input_manifest_sha256"))
            != projection_hash
        ):
            raise ValueError("analysis belongs to another projection")
    changes = []
    pooling = []
    selective = []
    for dataset, modes in diag["datasets"].items():
        for mode, results in modes.items():
            old, new = legacy["datasets"][dataset][mode]["pooling"], results["pooling"]
            points = deps["mode_points"][f"{dataset}/{mode}"]
            infer = reports["in_domain"]["contrasts"][f"{dataset}_to_{dataset}/{mode}"]
            for name, side in (("raw", "right"), ("isotonic", "left")):
                for metric in METRICS:
                    value = new[f"pooled_{name}"][metric]
                    expected = points["raw"] if name == "raw" else points["calibrators"]["isotonic"]
                    if (
                        abs(value - expected[metric]) > 1e-12
                        or abs(value - infer["metrics"][metric][side]["point"]) > 1e-12
                    ):
                        raise ValueError("independent point calculations differ")
                    if mode != "base_crops" and abs(old[f"pooled_{name}"][metric] - value) > 1e-12:
                        raise ValueError("unaffected mode point changed")
            if mode == "base_crops":
                changes.append(
                    {
                        "dataset": dataset,
                        "old_matched_test_rows": old["test"]["rows"],
                        "new_matched_test_rows": new["test"]["rows"],
                        "old_correct_matches": old["test"]["positives"],
                        "new_correct_matches": new["test"]["positives"],
                        "old_raw": old["pooled_raw"],
                        "new_raw": new["pooled_raw"],
                        "old_isotonic": old["pooled_isotonic"],
                        "new_isotonic": new["pooled_isotonic"],
                    }
                )
            pooling.append(
                {
                    "dataset": dataset,
                    "mode": mode,
                    **{
                        k: v
                        for k, v in new.items()
                        if k
                        not in {
                            "validation",
                            "test",
                            "conditions",
                            "bin_residual_mass",
                            "sum_absolute_condition_bin_masses",
                        }
                    },
                }
            )
            selective.extend(
                {
                    "dataset": dataset,
                    "mode": mode,
                    "gt_exposures": results["selective"]["gt_exposures"],
                    **policy,
                }
                for policy in results["selective"]["policies"]
            )
    sensitivities = []
    for path in sorted((args.root / "corrected_analysis_v1").glob("*.json")):
        if path.name in [*PRIMARY.values(), "diagnostics.json"]:
            continue
        report = read("corrected_analysis_v1/" + path.name)
        task = report["task"]
        verify_contrasts(report, len(reports[task]["contrasts"]))
        if report["input_manifest_sha256"] != projection_hash:
            raise ValueError("sensitivity projection differs")
        baseline = reports[task]["contrasts"]
        changed = []
        for key, value in report["contrasts"].items():
            if task == "in_domain":
                if value.get("all_three_improve") != baseline[key].get("all_three_improve"):
                    changed.append(key)
            elif value.get("inference") != baseline[key].get("inference"):
                changed.append(key)
        sensitivities.append(
            {
                "task": task,
                "design": report["design"],
                "omitted_trace": report["nominal_trace_omitted"],
                **sensitivity_counts(task, report["contrasts"]),
                "changed_classifications_either_margin": changed,
                "contrasts": report["contrasts"],
            }
        )
    paired_sensitivities = []
    for path in sorted(args.root.glob("corrected_paired_omit_*_v1.json")):
        report = read(path.name)
        if report["projection_manifest_sha256"] != projection_hash or len(report["paired"]) != 96:
            raise ValueError("paired sensitivity grid differs")
        paired_sensitivities.append(report)
    if len(paired_sensitivities) != 5:
        raise ValueError("not all paired trace omissions available")
    summary = {
        "pooled_improvement_cells": sum(
            x["all_three_improve"] for x in reports["in_domain"]["contrasts"].values()
        ),
        "condition_all": inference_counts(reports["holdouts"]["contrasts"]),
        "condition_retained": inference_counts(reports["holdouts"]["contrasts"], retained=True),
        "condition_retained_0.01": inference_counts(reports["holdouts"]["contrasts"], "0.01", True),
        "domain": inference_counts(reports["cross_domain"]["contrasts"]),
        "primary_interface": inference_counts(reports["score_interface"]["contrasts"]),
        "channel_exposures": channel["exposures"],
        "cleval_cases": len(cleval["cases"]),
        "unaffected_mode_points_identical": True,
        "independent_pooled_point_checks": "pass",
    }
    output = {
        "status": "complete",
        "scope": "numerical reconciliation, not independent OCR validation",
        "inputs": inputs,
        "export_script_sha256": sha256_file(Path(__file__)),
        "projection_parent_sha256": projection["parent_manifest_sha256"],
        "summary": summary,
        "geometry_changes": changes,
        "primary_metric_contrasts": contrast_rows(reports["in_domain"]["contrasts"]),
        "condition_holdouts": reports["holdouts"]["contrasts"],
        "domain_transfer": reports["cross_domain"]["contrasts"],
        "interface_transfer": reports["score_interface"]["contrasts"],
        "transfer_diagnostics": public_diagnostic(
            {k: diag[k] for k in ("condition_transfer", "cross_domain", "score_interface")}
        ),
        "sensitivities": sensitivities,
        "paired": deps["paired"],
        "paired_sensitivities": paired_sensitivities,
        "pooling": pooling,
        "acceptance_policies": selective,
        "detection_iou": deps["detection_iou"],
        "channel_summaries": channel["summaries"],
        "channel_conditions": channel["conditions"],
        "segmentation": segmentation_summary(cleval["cases"]),
    }
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "evidence.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    sections = [
        table("Summary", [{"result": k, "value": v} for k, v in summary.items()]),
        table("Crop correction", changes),
        table("All 24 paired primary metric contrasts", output["primary_metric_contrasts"]),
    ]
    for name, task in (
        ("All 72 condition holdouts", "holdouts"),
        ("Domain transfer", "cross_domain"),
        ("Primary score-interface transfer", "score_interface"),
    ):
        sections.append(table(name, contrast_rows(reports[task]["contrasts"])))
    sections.extend(
        [
            table(
                "Resampling and trace-omission sensitivities",
                [{k: v for k, v in x.items() if k != "contrasts"} for x in sensitivities],
            ),
            table("Segmentation-aware evaluation", output["segmentation"]),
            table("Illustrative acceptance policies", selective),
            table("Attained channels", channel["summaries"]),
        ]
    )
    page = (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Array revision numerical evidence</title>"
        "<style>body{font:14px system-ui;margin:28px;color:#222}h2{margin-top:40px}.table{overflow:auto}"
        "table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:7px;vertical-align:top}"
        "th{background:#eee;text-align:left}td{max-width:440px;overflow-wrap:anywhere}</style>"
        "<h1>Revision numerical evidence</h1><p>All metrics and intervals below use the corrected crop geometry. "
        "Differences are left minus right; primary comparisons use isotonic minus raw, and transfers use "
        "cross-fit minus target-fit. ECE equivalence does not establish decision equivalence. "
        "Segmentation summaries are automated character-level measurements, not manual adjudications. "
        "Full precision, fitting support and all sensitivity intervals are in the accompanying evidence.json.</p>"
        "<p>Null sensitivity summaries mean not applicable: in-domain analyses test improvement, "
        "whereas transfers test ECE equivalence. Unevaluable transfer comparisons are identified "
        "separately with their reason.</p>"
        + "".join(sections)
        + "</html>"
    )
    (args.output / "index.html").write_text(page)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
