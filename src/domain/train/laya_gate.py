"""Export gate for Laya decision models (ROS-58).

The pet's SmolLM gate (``evaluate.PASS_THRESHOLD``) measures parse rate and is unchanged.
Laya is scored differently: a prediction counts as correct when its top option is in the
row's equivalence group (see ``laya_decisions.to_laya_row``), and calibration is ECE as
reported by ``laya.train.finetune``. Thresholds were agreed on ROS-58: group accuracy at
least 0.85 and ECE at most 0.15.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

MIN_GROUP_ACCURACY = 0.85
MAX_ECE = 0.15


def top_option(probabilities: Mapping[str, float]) -> str | None:
    """The option with the highest probability, or None if there are no options."""
    if not probabilities:
        return None
    return max(probabilities, key=lambda k: probabilities[k])


def group_of(row: Mapping[str, Any], question_id: str = "action") -> set[str]:
    """The options a row's gold probability gives weight to."""
    gold = row["gold"][question_id]["probabilities"]
    return {k for k, v in gold.items() if v > 0}


def group_accuracy(rows: Iterable[Mapping[str, Any]], predictions: Iterable[Mapping[str, float]]) -> float:
    """Share of rows whose top predicted option is in the row's gold group.

    ``predictions`` is one probability dict per row, in the same order as ``rows``.
    Raises ValueError on a length mismatch or an empty input.
    """
    row_list = list(rows)
    pred_list = list(predictions)
    if len(row_list) != len(pred_list):
        raise ValueError(f"{len(row_list)} rows but {len(pred_list)} predictions")
    if not row_list:
        raise ValueError("no rows to score")
    hits = sum(1 for row, probs in zip(row_list, pred_list) if top_option(probs) in group_of(row))
    return hits / len(row_list)


def laya_gate_passes(group_acc: float, ece: float) -> bool:
    """True when the model meets both thresholds."""
    return group_acc >= MIN_GROUP_ACCURACY and ece <= MAX_ECE
