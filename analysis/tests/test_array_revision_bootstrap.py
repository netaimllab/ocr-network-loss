import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from paper.array_revision_bootstrap import Packed, classification, comparison, paired_weights


def rows():
    rng = np.random.default_rng(45)
    return [dict(raw_conf=float(rng.choice([0, .1, .2, .4, .7, .8, 1])),
                 correct=int(rng.random() < .6), image_id=f"p{i//12}",
                 trace_seed=(i//4) % 3, channel_seed=(i//12)*17+(i//4)%3)
            for i in range(60)]


def test_packed_isotonic_matches_literal_row_repetition():
    data = rows()
    packed = Packed(data)
    rng = np.random.default_rng(3)
    test = np.linspace(0, 1, 101)
    for _ in range(20):
        weights = packed.draw(rng, True)
        idx = np.repeat(np.arange(len(data)), weights.astype(int))
        expected = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            packed.x[idx], packed.y[idx]).predict(test)
        actual, _ = packed.predict(weights, test)
        np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_paired_resampling_keeps_same_page_trace_multiplicity():
    left = Packed(rows())
    right = Packed(rows()[::2])
    lweights, rweights = paired_weights(left, right, np.random.default_rng(8), True)
    lm = {(r["image_id"], r["trace_seed"]): w for r, w in zip(left.rows, lweights, strict=True)}
    rm = {(r["image_id"], r["trace_seed"]): w for r, w in zip(right.rows, rweights, strict=True)}
    assert lm == rm


@pytest.mark.parametrize("design", ["page_trace", "page_only", "linked_seed_product"])
def test_identical_paired_maps_have_exact_zero_transfer_difference(design):
    data = rows()
    result = comparison(data, data, data, n_boot=40, seed=2, design=design, paired=True)
    assert result["n_boot_valid"] == 40
    for metric in result["metrics"].values():
        assert metric["delta"]["point"] == 0
        assert metric["delta"]["ci90"] == [0, 0]
    assert result["positive_equivalence_eligible"] is False
    assert result["inference"] == {"0.02": "inconclusive", "0.01": "inconclusive"}


def test_one_class_fits_and_empty_support_are_explicit():
    data = [dict(r, correct=1) for r in rows()]
    result = comparison(data, None, data, n_boot=20, seed=2, design="page_only")
    assert result["one_class_fits"]["source"] == 20
    assert result["one_class_fits"]["target"] == 0
    assert comparison([], None, data, n_boot=20, seed=2, design="page_only")["status"] == "unevaluable"


def test_inference_boundary_and_no_equivalence_from_nonsignificance():
    assert classification([-.02, .02], .02) == "equivalent"
    assert classification([.01, .03], .02) == "inconclusive"
    assert classification([-.1, .1], .02) == "inconclusive"
    assert classification([.021, .03], .02) == "non_equivalent"
    assert classification(None, .02) == "unevaluable"
    assert classification([0, 0], .02, eligible=False) == "inconclusive"
    assert classification([.021, .03], .02, eligible=False) == "non_equivalent"


@pytest.mark.parametrize("one_class_role", ["target", "test"])
def test_one_class_transfer_cannot_support_equivalence(one_class_role):
    source = rows()
    target = [dict(r, raw_conf=1-r["raw_conf"]) for r in rows()]
    test = rows()
    if one_class_role == "target":
        target = [dict(r, correct=1) for r in target]
    else:
        test = [dict(r, correct=1) for r in test]
    result = comparison(source, target, test, n_boot=20, seed=2, design="page_trace", paired=True)
    assert result["positive_equivalence_eligible"] is False
    assert "equivalent" not in result["inference"].values()


def test_aggregation_rejects_stale_ineligible_equivalence():
    from paper.array_revision_evidence import inference_counts

    invalid = {"case": {"positive_equivalence_eligible": False,
                        "inference": {"0.02": "equivalent", "0.01": "inconclusive"}}}
    with pytest.raises(ValueError, match="ineligible comparison"):
        inference_counts(invalid)
