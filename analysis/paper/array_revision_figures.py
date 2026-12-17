"""Render manuscript figures and condition tables from verified analysis inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from docsemharq.experiments.manifests import sha256_file
from paper.array_condition_appendix import render_appendix
from paper.array_revision_data import load_rows
from paper.array_revision_diagnostics import arrays, metrics
from paper.gt_calibration_report import CALIBRATORS, _fit_predict

MODES = ("clean", "full_page", "tiled", "base_crops")
LABELS = {
    "clean": "Clean",
    "full_page": "Full page",
    "tiled": "Tiled",
    "base_crops": "Base plus crops",
}
COLORS = dict(zip(MODES, ("#555555", "#0072B2", "#D55E00", "#009E73")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--package", type=Path, help="Directory containing numerical records and analysis results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {}

    def read(name):
        path = args.root / name
        inputs[name] = sha256_file(path)
        data = json.loads(path.read_text())
        if data["status"] != "complete":
            raise ValueError(f"incomplete figure input: {name}")
        return data

    if args.package:
        path = args.package / "results/figure_inputs.json"
        inputs["results/figure_inputs.json"] = sha256_file(path)
        bundle = json.loads(path.read_text())
        deps, diag, primary, domain = (bundle[k] for k in ("dependencies", "diagnostics", "primary", "domain"))
        projection = args.package / "data/projection"
    else:
        deps = read("corrected_manuscript_dependencies_v1.json")
        diag = read("corrected_analysis_v1/diagnostics.json")
        primary = read("corrected_analysis_v1/03_in_domain_page_trace_omit_None.json")["contrasts"]
        domain = read("corrected_analysis_v1/04_cross_domain_page_trace_omit_None.json")["contrasts"]
        projection = args.root / "corrected_projection_v1"
    projection_hash = sha256_file(projection / "manifest.json")
    if (
        deps["projection_manifest_sha256"] != projection_hash
        or diag["input_manifest_sha256"] != projection_hash
    ):
        raise ValueError("mixed figure provenance")
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update(
        {
            "font.size": 12,
            "font.family": "DejaVu Sans",
            "figure.constrained_layout.wspace": 0.12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 240,
        }
    )

    def save(fig, name):
        fig.savefig(
            args.output / name,
            bbox_inches="tight",
            metadata={"Creator": "Matplotlib", "Author": "", "CreationDate": None, "ModDate": None},
        )
        plt.close(fig)

    names = [f"{d}_to_{d}/{m}" for d in ("sroie", "funsd") for m in MODES]
    fig, axes = plt.subplots(1, 3, figsize=(9, 5.2), sharey=True, layout="constrained")
    for axis, metric in zip(axes, ("ece", "brier", "nll")):
        for i, name in enumerate(names):
            value = primary[name]["metrics"][metric]["delta"]
            axis.hlines(i, *value["ci95"], color="#0072B2", linewidth=1.8)
            axis.plot(value["point"], i, "o", color="#0072B2", markersize=5)
        axis.axvline(0, color="#555555", linestyle=":")
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlabel(
            f"Isotonic minus raw\n{metric.upper() if metric != 'brier' else 'Brier score'}",
            fontsize=14,
        )
        axis.tick_params(labelsize=14)
    axes[0].set_yticks(
        range(8), [f"{n.split('_to_')[0].upper()}: {LABELS[n.split('/')[1]]}" for n in names]
    )
    axes[0].invert_yaxis()
    fig.suptitle("Negative differences favor isotonic calibration", fontsize=14)
    save(fig, "paired_calibration.pdf")

    fig, axis = plt.subplots(figsize=(7.2, 5.1), layout="constrained")
    ordered = [
        f"{a}_to_{b}/{m}" for a, b in (("sroie", "funsd"), ("funsd", "sroie")) for m in MODES
    ]
    axis.axvspan(-0.02, 0.02, color="#009E73", alpha=0.14, label=r"Equivalence band: $\pm 0.02$")
    for i, key in enumerate(ordered):
        row = domain[key]
        value = row["metrics"]["ece"]["delta"]
        color = "#D55E00" if row["inference"]["0.02"] == "non_equivalent" else "#555555"
        axis.hlines(i, *value["ci90"], color=color, linewidth=1.8)
        axis.plot(value["point"], i, "o", color=color)
    axis.axvline(0, color="#555555", linestyle=":")
    axis.set_yticks(
        range(8),
        [
            f"{k.split('/')[0].upper().replace('_TO_', ' to ')}: {LABELS[k.split('/')[1]]}"
            for k in ordered
        ],
    )
    axis.invert_yaxis()
    axis.set_xlabel("Cross-fit minus target-fit ECE (90% interval)")
    fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", fontsize=12, frameon=False)
    axis.grid(axis="x", alpha=0.2)
    save(fig, "cross_domain.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4), layout="constrained", sharey=True)
    for axis, ds in zip(axes, ("sroie", "funsd")):
        for metric, color, marker in (("precision", "#0072B2", "o"), ("recall", "#D55E00", "s")):
            axis.plot(
                [0.3, 0.5, 0.7],
                [deps["detection_iou"][f"{ds}/{t}/compressed"][metric] for t in (0.3, 0.5, 0.7)],
                marker=marker,
                color=color,
                label=metric.capitalize(),
            )
        axis.axvline(0.5, color="#777777", linestyle=":")
        axis.set_title(ds.upper())
        axis.set_ylim(0, 1)
        axis.set_xticks([0.3, 0.5, 0.7])
        axis.set_xlabel("Matching IoU threshold")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Micro detection score")
    axes[1].legend()
    save(fig, "detection_iou.pdf")

    condition_rows = []
    for ds in ("funsd", "sroie"):
        rows = load_rows(projection, ds, "samples", matched_only=True, primary_only=True)
        detection = load_rows(projection, ds, "detection", primary_only=True)
        for mode in MODES[1:]:
            train = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "val"]
            test = [r for r in rows if r["reconstruction_mode"] == mode and r["split"] == "test"]
            x, y = arrays(test)
            predictions = {
                k: np.asarray(_fit_predict(factory, train, test))
                for k, factory in CALIBRATORS.items()
            }
            groups = defaultdict(list)
            for i, r in enumerate(test):
                groups[(r["nominal_budget_bits"], r["loss_rate"])].append(i)
            for budget in (40960, 81920, 163840, 327680):
                for loss in (0.0, 0.05, 0.1, 0.2):
                    ids = groups[(budget, loss)]
                    det = [
                        r
                        for r in detection
                        if r["split"] == "test"
                        and r["reconstruction_mode"] == mode
                        and r["nominal_budget_bits"] == budget
                        and r["loss_rate"] == loss
                    ]
                    gt = sum(r["n_gt"] for r in det)
                    count = sum(r["n_predictions"] for r in det)
                    matched = sum(r["n_matched"] for r in det)
                    if matched != len(ids):
                        raise ValueError("condition support differs")
                    point = (
                        {
                            "raw": metrics(x[ids], y[ids]),
                            "calibrated": {
                                k: metrics(p[ids], y[ids]) for k, p in predictions.items()
                            },
                        }
                        if ids
                        else None
                    )
                    existing = next(
                        c
                        for c in diag["datasets"][ds][mode]["pooling"]["conditions"]
                        if c["condition"][3:5] == [budget, loss]
                    )
                    if point and any(
                        abs(point["calibrated"]["isotonic"][m] - existing["isotonic"][m]) > 1e-12
                        for m in ("ece", "brier", "nll")
                    ):
                        raise ValueError("condition points differ from independent diagnostics")
                    condition_rows.append(
                        {
                            "dataset": ds,
                            "mode": mode,
                            "budget": budget,
                            "loss": loss,
                            "matched": matched,
                            "pages": len({test[i]["image_id"] for i in ids}),
                            "total_pages": 53 if ds == "sroie" else 40,
                            "point": point,
                            "precision": matched / count if count else None,
                            "recall": matched / gt,
                        }
                    )
    (args.output / "condition_results.tex").write_text(render_appendix(condition_rows))
    (args.output / "condition_points.json").write_text(
        json.dumps(condition_rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.2), layout="constrained", sharey=True)
    for axis, ds in zip(axes, ("sroie", "funsd")):
        for mode, marker in zip(MODES[1:], ("o", "s", "^")):
            points = [
                r for r in condition_rows if r["dataset"] == ds and r["mode"] == mode and r["point"]
            ]
            axis.scatter(
                [r["recall"] for r in points],
                [r["point"]["calibrated"]["isotonic"]["ece"] for r in points],
                s=[70 * r["pages"] / r["total_pages"] for r in points],
                color=COLORS[mode],
                marker=marker,
                label=LABELS[mode],
                alpha=0.8,
                edgecolors="black",
                linewidths=0.3,
            )
        axis.set_title(ds.upper())
        axis.set_xlabel("Detection recall\n(all annotation exposures)")
        axis.set_xlim(-0.02, 1)
        axis.set_ylim(-0.01, 0.32)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Isotonic ECE (matched regions)")
    axes[0].legend(loc="upper right", fontsize=12)
    size_handles = [
        axes[0].scatter([], [], s=70 * fraction, color="#777777", edgecolors="black",
                        linewidths=0.3, label=f"{fraction:.0%}")
        for fraction in (.25, .5, 1.)
    ]
    fig.legend(handles=size_handles, loc="outside lower center", ncols=3,
               title="Test pages with matches", fontsize=11, title_fontsize=11)
    axes[1].text(
        0.95,
        0.96,
        "Full page: 320 Kibit,\n20% loss; recall = 0;\nECE undefined",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "pad": 4},
    )
    save(fig, "calibration_detection.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), layout="constrained", sharex=True, sharey=True)
    for i, ds in enumerate(("sroie", "funsd")):
        for j, mode in enumerate(("clean", "pooled_compressed")):
            axis = axes[i, j]
            row = deps["reliability"][f"{ds}/{mode}"]
            for name, color in (("raw", "#D55E00"), ("isotonic", "#0072B2")):
                vals = row[name]
                axis.plot(
                    [v["mean_conf"] for v in vals],
                    [v["mean_acc"] for v in vals],
                    color=color,
                    linewidth=0.7,
                )
                axis.scatter(
                    [v["mean_conf"] for v in vals],
                    [v["mean_acc"] for v in vals],
                    s=[float(np.clip(v["count"] ** 0.5, 8, 85)) for v in vals],
                    label=name.capitalize(),
                    color=color,
                )
            axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=0.8)
            axis.set_title(f"{ds.upper()}:\n{mode.replace('_', ' ')}")
            axis.set_xlim(-0.03, 1.03)
            axis.set_ylim(-0.03, 1.03)
            axis.set_xticks(np.linspace(0, 1, 6))
            axis.set_yticks(np.linspace(0, 1, 6))
            axis.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 0].set_ylabel("Observed correctness")
    axes[1, 0].set_ylabel("Observed correctness")
    axes[1, 0].set_xlabel("Mean confidence")
    axes[1, 1].set_xlabel("Mean confidence")
    save(fig, "reliability.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.8), layout="constrained", sharey=True)
    for axis, ds in zip(axes, ("sroie", "funsd")):
        for mode in MODES:
            row = diag["datasets"][ds][mode]["selective"]
            for score, style in (("raw", "-"), ("isotonic", "--")):
                vals = row[f"{score}_curve"]
                axis.plot(
                    [v["coverage"] for v in vals],
                    [v["accepted_risk"] for v in vals],
                    linestyle=style,
                    color=COLORS[mode],
                    marker="o" if score == "raw" else "x",
                    markersize=4,
                )
        axis.set_title(ds.upper())
        axis.set_xticks([0.25, 0.5, 0.75, 1.0])
        axis.set_xlabel("Matched-region coverage")
        axis.set_ylim(0, 0.7)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Accepted risk (lower is better)")
    handles = [Line2D([0], [0], color=COLORS[m], label=LABELS[m]) for m in MODES]
    handles += [
        Line2D([0], [0], color="black", label="Raw", linestyle="-"),
        Line2D([0], [0], color="black", label="Isotonic", linestyle="--"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "risk_coverage.pdf")
    files = {p.name: sha256_file(p) for p in args.output.iterdir() if p.is_file()}
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "inputs": inputs,
                "projection_manifest_sha256": projection_hash,
                "script_sha256": sha256_file(Path(__file__)),
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print("Six figures and 96 condition rows generated")


if __name__ == "__main__":
    main()
