"""Unit tests for the Laya export gate (domain/train/laya_gate.py)."""

from __future__ import annotations

import pytest

from domain.train.laya_gate import (
    MAX_ECE,
    MIN_GROUP_ACCURACY,
    group_accuracy,
    group_of,
    laya_ece,
    laya_export_blocker,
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



def test_laya_ece_reads_post_finetune_evaluation_only() -> None:
    assert laya_ece({"after": {"ece": 0.12}}) == pytest.approx(0.12)
    assert laya_ece({"before": {"ece": 0.4}, "after": None}) is None  # before-fit ECE never stands in
    assert laya_ece({}) is None


@pytest.mark.parametrize(
    ("summary", "reason_has"),
    [
        (None, "laya_eval.json is missing"),
        ({"group_accuracy": 0.9}, "lacks group_accuracy or ece"),
        ({"ece": 0.1}, "lacks group_accuracy or ece"),
        ({"group_accuracy": 0.9, "ece": 0.2}, "do not meet the gate"),
        ({"group_accuracy": 0.8, "ece": 0.1}, "do not meet the gate"),
    ],
)
def test_export_blocker_names_the_failing_input(summary, reason_has: str) -> None:
    reason = laya_export_blocker(summary)
    assert reason is not None and reason_has in reason


def test_export_blocker_is_none_when_gate_passes() -> None:
    assert laya_export_blocker({"group_accuracy": 0.85, "ece": 0.15, "n_rows": 10}) is None
