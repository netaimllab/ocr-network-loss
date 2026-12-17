import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from docsemharq.codecs.roi import RoiConfig, initial_allocation
from docsemharq.core import ChannelState, Region

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def legacy():
    fixture = ROOT / "tests/fixtures/legacy_roi.py"
    source = fixture.read_text()
    module = types.ModuleType("legacy_roi_for_test")
    sys.modules[module.__name__] = module
    exec(compile(source, "legacy_roi.py", "exec"), module.__dict__)
    yield module
    del sys.modules[module.__name__]


@pytest.mark.parametrize("budget", [40960, 81920, 163840, 327680])
def test_corrected_allocator_keeps_exact_original_packets_and_costs(legacy, budget):
    image = Image.new("RGB", (256, 256))
    image.putdata([((i * 7) % 256, (i * 11) % 256, (i // 256 * 13) % 256)
                   for i in range(256 * 256)])
    regions = [Region("im", i, box, "text", "x", 1, criticality=1)
               for i, box in enumerate([(0, 0, 40, 25), (20, 20, 100, 50),
                                         (210, 220, 260, 270)], 1)]
    kwargs = dict(image_id="im", b_max=budget, t_max_ms=10000,
                  channel_state=ChannelState(0.1), image=image,
                  cfg=RoiConfig(base_fraction=0.45, base_long_side=512))
    expected_packets, expected_log = legacy.initial_allocation(regions, **kwargs)
    packets, log = initial_allocation(regions, **kwargs)
    assert packets == expected_packets
    old_meta = expected_log.pop("transmit_meta")
    new_meta = log.pop("transmit_meta")
    assert log == expected_log
    assert old_meta.keys() == new_meta.keys()
    assert old_meta["regions"].keys() == new_meta["regions"].keys()
    for rid in new_meta["regions"]:
        old_meta["regions"][rid].pop("bbox_xyxy")
        new_meta["regions"][rid].pop("bbox_xyxy")
    assert old_meta == new_meta
