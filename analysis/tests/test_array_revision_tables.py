from paper.array_revision_tables import MODES, secondary_metrics, secondary_table


def test_empty_secondary_metrics_remain_undefined():
    assert secondary_metrics([], [])["status"] == "undefined"


def test_constant_scores_do_not_identify_logistic_slope():
    result = secondary_metrics([.5, .5], [0, 1])
    assert result["calibration_fit_reason"] == "constant_score"
    assert result["calibration_intercept_slope"] == {"intercept": None, "slope": None}
    assert result["aurc"] == .5


def test_one_class_fit_and_secondary_targets():
    result = secondary_metrics([.3, .9], [1, 1])
    assert result["calibration_fit_reason"] == "one_class_labels"
    assert [v["target_risk"] for v in result["coverage_at_target_risk"]] == [.05, .1, .2]


def test_secondary_table_describes_probability_clipping_before_logits():
    metrics = secondary_metrics([.3, .9], [1, 1])
    report = {"secondary": {
        f"{dataset}/{mode}": {"scores": {"raw": metrics, "isotonic": metrics}}
        for dataset in ("sroie", "funsd") for mode in MODES
    }}
    text = secondary_table(report)
    assert "logits of confidence values clipped to $[10^{-6},1-10^{-6}]$" in text
    assert "confidence logits clipped" not in text
