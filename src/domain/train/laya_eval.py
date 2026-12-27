"""Laya eval step: scores a fine-tuned Laya model and writes ``laya_eval.json`` (ROS-60).

Group accuracy is measured on the eval rows with a caller-supplied ``predict`` function, which
returns the action probabilities for one row. ECE is taken from laya's ``train_report.json``
(the post-fine-tune evaluation), so the gate uses the value laya itself reports.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from domain.train.laya_gate import group_accuracy, laya_ece

Predict = Callable[[Mapping[str, Any]], Mapping[str, float]]


def run_laya_eval(
    eval_rows: Path,
    predict: Predict,
    train_report: Mapping[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Score ``eval_rows`` (Laya JSONL) and write the summary to ``out_path``.

    Raises ValueError when there are no rows or the report has no post-fine-tune ECE, so an
    unscorable model never produces a summary that could pass the gate.
    """
    rows = [json.loads(line) for line in eval_rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no eval rows in {eval_rows}")
    ece = laya_ece(train_report)
    if ece is None:
        raise ValueError("train_report.json has no post-fine-tune ECE")

    predictions = [predict(row) for row in rows]
    summary: dict[str, Any] = {
        "group_accuracy": group_accuracy(rows, predictions),
        "ece": ece,
        "n_rows": len(rows),
        "ece_source": "train_report.json:after",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
