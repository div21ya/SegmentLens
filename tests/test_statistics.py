import pytest

from segmentlens.statistics import adjust_p_values, exact_mcnemar_p_value, wilson_interval


def test_wilson_contains_estimate() -> None:
    interval = wilson_interval(8, 10)
    assert interval.lower < 0.8 < interval.upper


def test_exact_mcnemar_detects_asymmetry() -> None:
    assert exact_mcnemar_p_value([True] * 10, [False] * 10) < 0.01
    assert exact_mcnemar_p_value([True, False], [False, True]) == 1.0


def test_multiple_testing_examples() -> None:
    values = [0.001, 0.008, 0.012, 0.03, 0.04, 0.20]
    assert adjust_p_values(values, "holm") == pytest.approx([0.006, 0.04, 0.048, 0.09, 0.09, 0.2])
    assert adjust_p_values(values, "bh") == pytest.approx([0.006, 0.024, 0.024, 0.045, 0.048, 0.2])
