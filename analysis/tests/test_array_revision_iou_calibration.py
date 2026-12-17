import pytest

from paper.array_revision_iou_calibration import summarize


def test_iou_summary_preserves_dataset_mode_threshold_and_split():
    rows = []
    for dataset in ("sroie", "funsd"):
        for threshold in (.3, .7):
            for mode in ("clean", "full_page", "tiled", "base_crops"):
                for split in ("val", "test"):
                    for i, (x, y) in enumerate(((.1, 0), (.9, 1))):
                        rows.append(dict(dataset=dataset, matching_iou_threshold=threshold,
                                         reconstruction_mode=mode, split=split, image_id=f"{split}-{i}",
                                         raw_conf=x, correct=y))
    result = summarize(rows)
    assert len(result) == 16
    for cell in result.values():
        assert cell["validation_rows"] == cell["test_rows"] == 2
        assert cell["validation_pages"] == cell["test_pages"] == 2
        assert cell["raw"]["ece"] == pytest.approx(.1)
        assert cell["isotonic"]["ece"] == 0
        assert cell["all_three_lower"]


def test_empty_sensitivity_cells_fail_explicitly():
    with pytest.raises(ValueError, match="Empty calibration cell"):
        summarize([])
