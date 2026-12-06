"""Unit tests for domain/laya_decisions.py and the shared pet action rules."""

from __future__ import annotations

import json
import random

import pytest

from domain.actions import Action
from domain.laya_decisions import (
    ACTION_DESCRIPTIONS,
    QUESTION_ID,
    question_for,
    state_from_request,
    to_laya_row,
    write_laya_jsonl,
)
from domain.models import InferenceRequest, PetStats, SceneData, SceneObject
from domain.pet_actions import available_actions
from domain.train.dataset import make_labelled_request


def _request(objects: list[SceneObject], tick: int = 0) -> InferenceRequest:
    return InferenceRequest(
        scene=SceneData(objects=objects, tick=tick),
        pet_stats=PetStats(hunger=0.9, boredom=0.1, social=0.2, toilet=0.1, tiredness=0.1),
    )


def test_available_actions_without_objects_are_only_always_available() -> None:
    assert set(available_actions(_request([]))) == {Action.TOILET, Action.IDLE, Action.EXPLORE}


def test_available_actions_follow_object_types() -> None:
    req = _request([SceneObject(id="b1", type="bowl", distance=1.0)])
    actions = set(available_actions(req))
    assert {Action.EAT, Action.DRINK} <= actions
    assert Action.PLAY not in actions and Action.SLEEP not in actions


def test_every_action_has_a_description() -> None:
    assert set(ACTION_DESCRIPTIONS) == set(Action)


def test_question_options_match_available_actions() -> None:
    req = _request([SceneObject(id="t1", type="toy", distance=2.0)])
    question = question_for(req)[QUESTION_ID]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {a.value for a in available_actions(req)}


def test_state_objects_are_sorted_nearest_first() -> None:
    req = _request(
        [
            SceneObject(id="far", type="toy", distance=9.0),
            SceneObject(id="near", type="bowl", distance=1.0),
        ]
    )
    state = state_from_request(req)
    assert [o["id"] for o in state["scene"]] == ["near", "far"]
    assert state["stats"]["hunger"] == pytest.approx(0.9)


def test_to_laya_row_has_state_questions_and_gold() -> None:
    req = _request([SceneObject(id="b1", type="bowl", distance=1.0)])
    row = to_laya_row(req, Action.EAT)
    assert row["gold"] == "EAT"
    assert set(row) == {"state", "questions", "gold"}
    assert "EAT" in row["questions"][QUESTION_ID]["criteria"]


def test_to_laya_row_rejects_unavailable_gold() -> None:
    with pytest.raises(ValueError, match="not available"):
        to_laya_row(_request([]), Action.EAT)


def test_generated_rows_are_always_valid() -> None:
    rng = random.Random(7)
    for _ in range(300):
        request, response, _ = make_labelled_request(rng)
        row = to_laya_row(request, response.action)
        assert row["gold"] in row["questions"][QUESTION_ID]["criteria"]


def test_write_laya_jsonl_round_trips(tmp_path) -> None:
    rows = [to_laya_row(_request([SceneObject(id="p", type="pet", distance=1.0)]), Action.FOLLOW)]
    rows.append(to_laya_row(_request([]), Action.IDLE))
    out = tmp_path / "nested" / "train.jsonl"
    assert write_laya_jsonl(out, rows) == 2
    loaded = [json.loads(line) for line in out.read_text().splitlines()]
    assert loaded == rows
