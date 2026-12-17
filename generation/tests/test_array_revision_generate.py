import hashlib
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from docsemharq.calibration import conditions
from docsemharq.calibration.ground_truth import build_gt_calibration_dataset
from docsemharq.codecs.roi import RoiConfig
from docsemharq.core import Region

SPEC = importlib.util.spec_from_file_location(
    "array_revision_generate", Path(__file__).parents[1] / "scripts/array_revision_generate.py"
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.mark.parametrize("mode", ["clean", "full_page", "tiled", "base_crops"])
@pytest.mark.parametrize("loss", [0.0, 0.2])
def test_observer_does_not_change_reconstruction_or_channel(mode, loss):
    image = Image.new("RGB", (128, 128), "white")
    image.paste((20, 30, 40), (20, 30, 80, 70))
    regions = [Region("im", 1, (20, 30, 80, 70), "text", "x", 1, criticality=1)]
    kwargs = dict(mode=mode, codec="webp", b_max=81920, loss_rate=loss,
                  seed=20260101, cfg=RoiConfig(), image_id="im")
    expected_image, expected_log = conditions.reconstruct_condition(image, regions, **kwargs)
    original = conditions.reconstruct_condition
    rows = []
    with driver.observe_reconstruction(rows):
        actual_image, actual_log = conditions.reconstruct_condition(image, regions, **kwargs)
    assert conditions.reconstruct_condition is original
    assert actual_image.tobytes() == expected_image.tobytes()
    assert actual_log == expected_log
    assert len(rows) == 1
    assert rows[0]["reconstruction_sha256"] == hashlib.sha256(actual_image.tobytes()).hexdigest()
    calls = rows[0]["channel_calls"]
    assert len(calls) == (0 if mode == "clean" else 1)
    for call in calls:
        assert call["num_sent"] == len(call["packet_payload_bytes"])
        assert call["num_lost"] == len(call["lost_packet_ids"])
        for stream in call["streams"].values():
            assert stream["survived"] == not_lost(stream, call)


def not_lost(stream, call):
    return not set(stream["packet_ids"]).intersection(call["lost_packet_ids"])


def test_observer_restores_functions_on_failure():
    original = conditions.reconstruct_condition
    with pytest.raises(RuntimeError), driver.observe_reconstruction([]):
        raise RuntimeError("test")
    assert conditions.reconstruct_condition is original


def test_generation_observer_preserves_matrix_and_derived_seed():
    image = Image.new("RGB", (64, 64), "white")
    rows = []
    with driver.observe_reconstruction(rows):
        samples, detection = build_gt_calibration_dataset(
            [{"image": image, "regions": [], "image_id": "im", "dataset": "test", "split": "val"}],
            lambda img: [], {"im": [((2, 2, 20, 20), "x")]},
            budgets=[81920], loss_rates=[0.0], channel_seeds=[20260101],
            reconstruction_modes=("base_crops",), item_index_offset=3,
            matching_iou_thresholds=(0.3, 0.5, 0.7),
        )
    assert not samples
    assert len(detection) == 3
    assert len(rows) == 1
    assert rows[0]["channel_seed"] == 20260101 + 3 * 17


def test_atomic_rows_refuse_to_overwrite(tmp_path):
    path = tmp_path / "rows.jsonl"
    driver.write_rows(path, [{"x": 1}])
    with pytest.raises(FileExistsError):
        driver.write_rows(path, [{"x": 2}])
    assert '"x": 1' in path.read_text()
