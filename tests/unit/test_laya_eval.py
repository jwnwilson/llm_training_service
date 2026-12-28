"""Tests for the Laya eval step (domain/train/laya_eval.py) and its /v1/systemone client (ROS-60)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from adapters.inference_laya import systemone_action_probabilities
from domain.train.laya_eval import run_laya_eval
from domain.train.laya_gate import LAYA_EVAL_FILE, laya_export_blocker

REPORT = {"before": {"ece": 0.4}, "after": {"ece": 0.12, "accuracy": 0.9}}


def _rows(path: Path, golds: list[dict[str, float]]) -> Path:
    lines = [
        json.dumps({"state": {"stats": {}}, "questions": {"action": {"options": list(g)}}, "gold": {"action": {"probabilities": g}}})
        for g in golds
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_run_laya_eval_writes_group_accuracy_and_ece(tmp_path: Path) -> None:
    rows = _rows(tmp_path / "eval.jsonl", [{"EAT": 0.5, "DRINK": 0.5}, {"PLAY": 1.0}])
    out = tmp_path / "out" / LAYA_EVAL_FILE

    # Both rows are answered correctly: DRINK is in the first group, PLAY in the second.
    def predict(row):
        return {"DRINK": 0.6, "IDLE": 0.4} if "EAT" in row["gold"]["action"]["probabilities"] else {"PLAY": 0.9}

    summary = run_laya_eval(rows, predict, REPORT, out)

    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written) >= {"group_accuracy", "ece", "n_rows"}
    assert written["group_accuracy"] == pytest.approx(1.0)
    assert written["ece"] == pytest.approx(0.12)  # laya's post-fine-tune ECE, copied unchanged
    assert written["n_rows"] == 2
    assert summary == written


def test_written_summary_is_what_the_export_gate_reads(tmp_path: Path) -> None:
    rows = _rows(tmp_path / "eval.jsonl", [{"EAT": 1.0}] * 4)
    summary = run_laya_eval(rows, lambda row: {"EAT": 0.9, "IDLE": 0.1}, REPORT, tmp_path / LAYA_EVAL_FILE)
    assert laya_export_blocker(summary) is None


def test_run_laya_eval_fails_closed_on_an_unscorable_model(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no eval rows"):
        run_laya_eval(empty, lambda row: {}, REPORT, tmp_path / LAYA_EVAL_FILE)

    rows = _rows(tmp_path / "eval.jsonl", [{"EAT": 1.0}])
    with pytest.raises(ValueError, match="no post-fine-tune ECE"):
        run_laya_eval(rows, lambda row: {"EAT": 1.0}, {"after": None}, tmp_path / LAYA_EVAL_FILE)
    assert not (tmp_path / LAYA_EVAL_FILE).exists()


def test_systemone_probabilities_posts_state_and_questions() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"answers": {"action": {"choice": "EAT", "probabilities": {"EAT": 0.7, "IDLE": 0.3}}}})

    row = {"state": {"stats": {}}, "questions": {"action": {"options": ["EAT"]}}}
    client = httpx.Client(transport=httpx.MockTransport(handler))
    probs = systemone_action_probabilities(client, "http://laya.test/", row)

    assert probs == {"EAT": 0.7, "IDLE": 0.3}
    assert seen["path"] == "/v1/systemone"
    assert seen["body"] == row


def test_systemone_probabilities_raises_on_server_error() -> None:
    """Unlike the pet adapter, the eval must not score a broken server as IDLE."""
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        systemone_action_probabilities(client, "http://laya.test", {"state": {}, "questions": {}})
