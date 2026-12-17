import pytest

from paper.array_revision_evidence import (
    contrast_rows, inference_counts, public_diagnostic, segmentation_summary, sensitivity_counts, table,
)


def test_public_diagnostics_remove_page_ids_and_local_paths_recursively():
    assert public_diagnostic({"fit": {"page_ids": ["sroie_1"], "rows": 4},
                              "items": [{"path": "/private", "count": 2}]}) == {
                                  "fit": {"rows": 4}, "items": [{"count": 2}]}


def test_holdout_counts_keep_unevaluable_and_filter_only_codec_family():
    values = {"funsd/codec/tiled/jp2": {"status": "unevaluable"},
              "funsd/loss/tiled/0.1": {"inference": {"0.02": "equivalent"}}}
    assert inference_counts(values) == {"unevaluable": 1, "equivalent": 1}
    assert inference_counts(values, retained=True) == {"equivalent": 1}


def test_improvement_sensitivity_does_not_claim_unevaluable_equivalence():
    values = {"funsd/clean": {"status": "complete", "all_three_improve": True}}
    assert sensitivity_counts("in_domain", values) == {
        "all_three_improve": 1, "inference_0.02": None, "retained_0.02": None}
    with pytest.raises(ValueError, match="do not test transfer equivalence"):
        inference_counts(values)


def test_transfer_sensitivity_does_not_claim_zero_improvements():
    values = {"funsd_to_sroie/clean": {"inference": {"0.02": "inconclusive"}}}
    assert sensitivity_counts("cross_domain", values) == {
        "all_three_improve": None, "inference_0.02": {"inconclusive": 1},
        "retained_0.02": None}


def test_unevaluable_table_row_retains_reason_not_zero():
    row = contrast_rows({"empty": {"status": "unevaluable", "reason": "no target support"}})[0]
    assert row["reason"] == "no target support"
    assert "delta" not in row


def test_html_table_escapes_content():
    rendered = table("A < B", [{"reason": "<script>"}])
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered


def test_segmentation_summary_uses_summed_counts_not_mean_page_recall():
    def case(gt, tp):
        stats = {"num_char_gt": gt, "num_char_det": gt, "num_char_tp_recall": tp,
                 "num_char_tp_precision": tp, "gran_score_recall": 0, "gran_score_precision": 0}
        return {"dataset": "funsd", "key": ["page", "clean"],
                "one_to_one": {"n_gt": 1, "n_matched": 1, "n_correct_matched": 1},
                "cleval": {"native_words": {"stats": {"det": stats, "e2e": stats}}}}
    result = segmentation_summary([case(1, 0), case(9, 9)])[0]
    assert result["e2e"]["recall"] == pytest.approx(.9)
