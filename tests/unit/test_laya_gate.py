"""Unit tests for the Laya export gate (domain/train/laya_gate.py)."""

from __future__ import annotations

import pytest

from domain.train.laya_gate import (
    MAX_ECE,
    MIN_GROUP_ACCURACY,
    group_accuracy,
    group_of,
    laya_gate_passes,
    top_option,
)


def _row(group: dict[str, float]) -> dict:
    return {"gold": {"action": {"probabilities": group}}}


def test_thresholds_match_the_agreed_gate() -> None:
    assert MIN_GROUP_ACCURACY == 0.85
    assert MAX_ECE == 0.15


def test_top_option_and_empty() -> None:
    assert top_option({"EAT": 0.2, "IDLE": 0.8}) == "IDLE"
    assert top_option({}) is None


def test_group_of_ignores_zero_weight_options() -> None:
    assert group_of(_row({"EAT": 0.5, "DRINK": 0.5, "IDLE": 0.0})) == {"EAT", "DRINK"}


def test_group_accuracy_counts_any_group_member() -> None:
    rows = [_row({"EAT": 0.5, "DRINK": 0.5}), _row({"PLAY": 1.0})]
    preds = [{"DRINK": 0.6, "IDLE": 0.4}, {"FETCH": 0.9, "PLAY": 0.1}]
    assert group_accuracy(rows, preds) == pytest.approx(0.5)


def test_group_accuracy_rejects_mismatched_or_empty_input() -> None:
    with pytest.raises(ValueError, match="predictions"):
        group_accuracy([_row({"EAT": 1.0})], [])
    with pytest.raises(ValueError, match="no rows"):
        group_accuracy([], [])


@pytest.mark.parametrize(
    ("acc", "ece", "expected"),
    [(0.885, 0.133, True), (0.85, 0.15, True), (0.849, 0.10, False), (0.95, 0.151, False)],
)
def test_gate_requires_both_thresholds(acc: float, ece: float, expected: bool) -> None:
    assert laya_gate_passes(acc, ece) is expected
