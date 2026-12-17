import pytest

from paper.array_revision_remaining import detection_summary, paired_comparison


def test_paired_identical_inputs_have_exact_zero_delta_every_replicate():
    rows = [{"image_id": f"p{i//4}", "gt_id": i, "trace_seed": i%2,
             "clean_score": .1+.1*(i%8), "degraded_score": .1+.1*(i%8),
             "clean_label": i%2, "degraded_label": i%2} for i in range(20)]
    result = paired_comparison(rows, rows, 20, 7)
    for score in ("raw", "isotonic"):
        for metric in ("ece", "brier", "nll"):
            assert result["estimates"][f"delta_{score}"][metric] == {"point": 0, "ci90": [0,0], "ci95": [0,0]}


def test_paired_empty_support_is_unevaluable_not_zero():
    result = paired_comparison([], [], 20, 7)
    assert result["status"] == "unevaluable"
    assert "estimates" not in result


def test_paired_points_reproduce_original_metric_implementation():
    from docsemharq.calibration.calibrators import IsotonicCalibrator
    from docsemharq.calibration.inference import nested_paired_condition_metrics
    from paper.gt_calibration_report import METRICS
    rows = [{"image_id": f"p{i//4}", "gt_id": i, "trace_seed": i%2,
             "clean_score": .1+.1*(i%8), "degraded_score": .1+.08*(i%8),
             "clean_label": i%2, "degraded_label": int(i%3 == 0)} for i in range(20)]
    original = nested_paired_condition_metrics(rows, rows, IsotonicCalibrator, METRICS, n_boot=10)
    fast = paired_comparison(rows, rows, 10, 7)
    for score, old_score in (("raw", "raw"), ("isotonic", "calibrated")):
        for metric in METRICS:
            assert fast["estimates"][f"delta_{score}"][metric]["point"] == pytest.approx(
                original["metrics"][metric][old_score]["delta_degraded_minus_clean"]["point"], abs=1e-12)


def test_detection_zeros_retain_gt_exposures_and_undefined_precision():
    row = {"image_id": "a", "n_gt": 10, "n_predictions": 0, "n_matched": 0}
    result = detection_summary([row])
    assert result["precision"] is None
    assert result["recall"] == result["f1"] == 0
    assert result["missed"] == 10
    result = detection_summary([row, {"image_id": "b", "n_gt": 5, "n_predictions": 5, "n_matched": 3}])
    assert result["precision"] == pytest.approx(.6)
    assert result["recall"] == pytest.approx(.2)


def test_numerical_mode_does_not_require_private_run_directories(tmp_path):
    import json
    from types import SimpleNamespace
    from paper.array_revision_remaining import validate_inputs

    manifest = {"status": "complete", "geometry": "corrected", "revision_manifest_sha256": "recorded"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    args = SimpleNamespace(projection=tmp_path, parent=None, corrected=None, numerical_only=True)
    assert validate_inputs(args) == manifest
    args.numerical_only = False
    with pytest.raises(ValueError, match="parent and corrected"):
        validate_inputs(args)
    args.numerical_only = True
    manifest["status"] = "building"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete corrected"):
        validate_inputs(args)
