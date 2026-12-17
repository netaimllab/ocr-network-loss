import pytest
import io

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from docsemharq.codecs.decode import decode_payload_bytes, reconstruct_page  # noqa: E402
from docsemharq.codecs.image_codec import resize_to_long_side  # noqa: E402
from docsemharq.codecs.roi import RoiConfig, initial_allocation  # noqa: E402
from docsemharq.core import ChannelState, Packet, Region  # noqa: E402


def _photo(w=1200, h=900):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 5 + y) % 256, (x * 11) % 256, (y * 7) % 256)
    return img


def _allocate(b_max=300_000):
    img = _photo()
    regions = [
        Region("im", 1, (100, 100, 400, 160), "total", "total 9.00", 0.99, criticality=0.95),
        Region("im", 2, (100, 220, 520, 300), "company", "acme", 0.95, criticality=0.9),
        Region("im", 3, (100, 360, 480, 430), "date", "2026", 0.95, criticality=0.85),
    ]
    packets, log = initial_allocation(
        regions, image_id="im", b_max=b_max, t_max_ms=10_000,
        channel_state=ChannelState(loss_rate=0.0, throughput_bps=2e6), image=img,
    )
    return img, packets, log


def test_transmit_meta_emitted():
    _img, _packets, log = _allocate()
    meta = log["transmit_meta"]
    assert meta["base_num_packets"] >= 1
    assert set(meta["regions"]) <= {"1", "2", "3"}
    for r in meta["regions"].values():
        assert len(r["bbox_xyxy"]) == 4
        assert r["num_packets"] >= 1


def test_reconstruct_no_loss_recovers_all():
    _img, packets, log = _allocate()
    meta = log["transmit_meta"]
    recon, rlog = reconstruct_page(packets, meta)  # all packets arrive
    assert recon.size == tuple(meta["transmission_size"])
    assert rlog["base_recovered"] is True
    assert rlog["regions_recovered"] == len(meta["regions"])
    assert rlog["regions_lost"] == 0


def test_reconstruct_drops_region_on_partial_loss():
    _img, packets, log = _allocate()
    meta = log["transmit_meta"]
    # Drop all packets belonging to region 1.
    received = [p for p in packets if 1 not in p.region_ids]
    recon, rlog = reconstruct_page(received, meta)
    assert recon.size == tuple(meta["transmission_size"])
    assert rlog["base_recovered"] is True            # base survives
    assert 1 in rlog["lost_ids"]                      # region 1 dropped
    assert 1 not in rlog["recovered_ids"]


def test_reconstruct_base_loss_returns_placeholder():
    _img, packets, log = _allocate()
    meta = log["transmit_meta"]
    received = [p for p in packets if p.group != "base_page"]  # base lost
    recon, rlog = reconstruct_page(received, meta)
    assert recon.size == tuple(meta["transmission_size"])      # still valid image
    assert rlog["base_recovered"] is False


def test_single_missing_crop_fragment_discards_entire_crop():
    _img, packets, log = _allocate()
    crop_packets = [p for p in packets if 1 in p.region_ids]
    assert len(crop_packets) > 1
    received = [p for p in packets if p.packet_id != crop_packets[0].packet_id]
    _, rlog = reconstruct_page(received, log["transmit_meta"])
    assert 1 in rlog["lost_ids"]
    assert 1 not in rlog["recovered_ids"]
    assert rlog["base_recovered"]


def test_overlapping_crops_preserve_metadata_order():
    packets = []
    regions = {}
    for rid, color, box in [(1, "red", [0, 0, 20, 20]), (2, "blue", [10, 10, 30, 30])]:
        buffer = io.BytesIO()
        Image.new("RGB", (20, 20), color).save(buffer, "PNG")
        packets.append(Packet(rid, "im", (rid,), "region_high", "png", 70, buffer.getvalue()))
        regions[str(rid)] = {"num_packets": 1, "bbox_xyxy": box}
    metadata = {"transmission_size": [32, 32], "base_num_packets": 0, "regions": regions}
    recon, log = reconstruct_page(list(reversed(packets)), metadata)
    assert recon.getpixel((5, 5)) == (255, 0, 0)
    assert recon.getpixel((15, 15)) == (0, 0, 255)
    assert log["recovered_ids"] == [1, 2]
    metadata["regions"] = dict(reversed(list(regions.items())))
    reversed_recon, _ = reconstruct_page(packets, metadata)
    assert reversed_recon.getpixel((15, 15)) == (255, 0, 0)


@pytest.mark.parametrize("bbox,pad,expected", [
    ((32, 40, 72, 60), 8, (24, 32, 80, 68)),
    ((0, 0, 20, 10), 8, (0, 0, 28, 18)),
    ((110, 116, 128, 128), 8, (102, 108, 128, 128)),
    ((-4, -3, 16, 10), 8, (0, 0, 24, 18)),
    ((32, 40, 72, 60), 0, (32, 40, 72, 60)),
])
def test_lossless_crop_preserves_geometry(bbox, pad, expected):
    image = _photo(128, 128)
    region = Region("im", 1, bbox, "text", "test", 0.99, criticality=1.0)
    cfg = RoiConfig(
        base_long_side=128, transmission_long_side=128, crop_padding_px=pad,
        base_codec="png", region_codec="png", fec_rate=1.0,
    )
    packets, log = initial_allocation(
        [region], image_id="im", b_max=1_000_000, t_max_ms=10_000,
        channel_state=ChannelState(loss_rate=0, throughput_bps=2e6), image=image, cfg=cfg,
    )
    meta = log["transmit_meta"]
    assert meta["regions"]["1"]["bbox_xyxy"] == list(expected)
    crop_packets = [p for p in packets if 1 in p.region_ids]
    crop = decode_payload_bytes(b"".join(p.payload for p in crop_packets))
    assert crop.tobytes() == image.crop(expected).tobytes()
    assert crop.size == (expected[2] - expected[0], expected[3] - expected[1])
    recon, rlog = reconstruct_page(packets, meta)
    assert rlog["regions_recovered"] == 1
    assert recon.tobytes() == image.tobytes()
    # Crop placement must also be correct when the base stream is lost.
    partial, _ = reconstruct_page(crop_packets, meta)
    assert partial.crop(expected).tobytes() == image.crop(expected).tobytes()


def test_lossless_crop_preserves_transmission_scaled_geometry():
    image = _photo(128, 128)
    expected, _ = resize_to_long_side(image, 64)
    region = Region("im", 1, (32, 40, 72, 60), "text", "test", 0.99, criticality=1.0)
    packets, log = initial_allocation(
        [region], image_id="im", b_max=1_000_000, t_max_ms=10_000,
        channel_state=ChannelState(loss_rate=0, throughput_bps=2e6), image=image,
        cfg=RoiConfig(base_long_side=64, transmission_long_side=64,
                      base_codec="png", region_codec="png", fec_rate=1.0),
    )
    assert log["transmit_meta"]["regions"]["1"]["bbox_xyxy"] == [8, 12, 44, 38]
    recon, rlog = reconstruct_page(packets, log["transmit_meta"])
    assert rlog["regions_recovered"] == 1
    assert recon.size == expected.size
    assert recon.tobytes() == expected.tobytes()
