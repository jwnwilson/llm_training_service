"""Fine-tune a Laya decision model on pet rows and score it for the export gate.

Runs inside the training job on any compute backend. The job only receives the training file,
so a seeded slice of it is held out: ``laya.train.finetune`` reports its post-fine-tune ECE on
that slice, and the checkpoint is then asked every held-out question to measure group accuracy.
Both land in ``laya_eval.json`` beside the checkpoint, which is what the export gate reads.

The ``laya`` package is imported lazily so this module loads without the training extra.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from domain.laya_decisions import QUESTION_ID, write_laya_jsonl
from domain.train.laya_eval import run_laya_eval
from domain.train.laya_gate import LAYA_EVAL_FILE

log = logging.getLogger(__name__)

HOLDOUT_FRACTION = 0.1
MIN_HOLDOUT_ROWS = 20


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Laya JSONL rows; blank lines are skipped."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_holdout(
    rows: list[dict[str, Any]], fraction: float = HOLDOUT_FRACTION, seed: int = 0
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Seeded (train, held-out) split. Raises ValueError when too few rows to hold any out."""
    held_n = max(MIN_HOLDOUT_ROWS, round(len(rows) * fraction))
    if len(rows) < 2 * held_n:
        raise ValueError(
            f"need at least {2 * held_n} Laya rows to train and hold out {held_n}, got {len(rows)}"
        )
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    held = set(order[:held_n])
    return [r for i, r in enumerate(rows) if i not in held], [r for i, r in enumerate(rows) if i in held]


def _write_progress(path: Path | None, fraction: float, detail: str) -> None:
    if path is not None:
        path.write_text(json.dumps({"fraction": fraction, "detail": detail}), encoding="utf-8")


def train_laya(
    train_data: Path,
    base_model: str,
    output_dir: Path,
    epochs: int,
    seed: int = 0,
    progress_path: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Fine-tune ``base_model`` on ``train_data`` into ``output_dir``; return the eval summary.

    ``output_dir`` ends up holding the checkpoint (``rl_agent_config.json``, ``model.safetensors``,
    ``encoder/``, ``tokenizer/``), ``train_report.json`` and ``laya_eval.json``.
    """
    from laya.train import TrainConfig, finetune

    rows = read_rows(train_data)
    train_rows, held_rows = split_holdout(rows, seed=seed)
    split_dir = output_dir.parent / "laya_split"
    train_path, held_path = split_dir / "train.jsonl", split_dir / "holdout.jsonl"
    write_laya_jsonl(train_path, train_rows)
    write_laya_jsonl(held_path, held_rows)
    log.info("laya split  train=%d  holdout=%d  base=%s  epochs=%d", len(train_rows), len(held_rows), base_model, epochs)

    _write_progress(progress_path, 0.2, f"fine-tuning {base_model} on {len(train_rows)} rows")
    result = finetune(
        str(train_path),
        base_model,
        str(output_dir),
        TrainConfig(epochs=epochs, seed=seed, eval_data=str(held_path)),
        device=device,
    )

    # finetune also leaves a full copy of the weights in checkpoint_latest/; the export and
    # the eval only need the final checkpoint, so drop the copy rather than upload it twice.
    shutil.rmtree(output_dir / "checkpoint_latest", ignore_errors=True)

    _write_progress(progress_path, 0.8, f"scoring {len(held_rows)} held-out rows")
    summary = score_checkpoint(output_dir, held_path, result["train_report"], device=device)
    log.info(
        "laya eval  group_accuracy=%.4f  ece=%.4f  rows=%d",
        summary["group_accuracy"], summary["ece"], summary["n_rows"],
    )
    return summary


def score_checkpoint(
    checkpoint: Path, rows_path: Path, train_report: Mapping[str, Any], device: str = "auto"
) -> dict[str, Any]:
    """Ask the fine-tuned checkpoint every row's question and write ``laya_eval.json`` beside it."""
    import laya

    agent = laya.load(str(checkpoint), device=None if device == "auto" else device)

    def predict(row: Mapping[str, Any]) -> Mapping[str, float]:
        answer = agent.system_one(row["state"], row["questions"])
        return answer["answers"][QUESTION_ID]["probabilities"]

    return run_laya_eval(rows_path, predict, train_report, checkpoint / LAYA_EVAL_FILE)
