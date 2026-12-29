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
from domain.train.dataset import label_group, make_labelled_request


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


def _stats_request(objects: list[SceneObject], **levels: float) -> InferenceRequest:
    base = {"hunger": 0.1, "boredom": 0.1, "social": 0.1, "toilet": 0.1, "tiredness": 0.1, **levels}
    return InferenceRequest(scene=SceneData(objects=objects, tick=0), pet_stats=PetStats(**base))


def test_state_ranks_needs_and_marks_urgency_and_reachability() -> None:
    req = _stats_request([SceneObject(id="p1", type="player", distance=3.0)], social=0.7, hunger=0.8, toilet=0.2)
    state = state_from_request(req)

    assert [n["need"] for n in state["needs_ranked"]][:3] == ["hunger", "social", "toilet"]
    hunger, social = state["needs_ranked"][0], state["needs_ranked"][1]
    assert hunger == {"need": "hunger", "level": 0.8, "urgent": True, "can_be_met_here": False}
    assert social["urgent"] and social["can_be_met_here"]
    # Hunger is the most urgent need but there is no bowl, so the pet cannot act on it.
    assert state["most_urgent_need"] == "hunger"
    assert state["most_urgent_need_can_be_met_here"] is False


def test_state_reports_no_urgent_need_below_the_threshold() -> None:
    state = state_from_request(_stats_request([], boredom=0.49))
    assert state["most_urgent_need"] == "none"
    assert state["most_urgent_need_can_be_met_here"] is False


def test_state_breaks_ties_in_the_labellers_order() -> None:
    state = state_from_request(_stats_request([], tiredness=0.9, social=0.9))
    assert state["needs_ranked"][0]["need"] == "tiredness"


def test_toilet_can_always_be_met() -> None:
    state = state_from_request(_stats_request([], toilet=0.95))
    assert state["most_urgent_need"] == "toilet"
    assert state["most_urgent_need_can_be_met_here"] is True


def test_state_lists_the_nearest_object_of_each_type() -> None:
    req = _stats_request([
        SceneObject(id="p-far", type="player", distance=20.0),
        SceneObject(id="p-near", type="player", distance=2.25),
        SceneObject(id="bowl_01", type="bowl", distance=7.0),
    ])
    assert state_from_request(req)["nearest"] == {
        "player": {"id": "p-near", "distance": 2.2},
        "bowl": {"id": "bowl_01", "distance": 7.0},
    }


@pytest.mark.parametrize("seed", range(5))
def test_derived_fields_agree_with_the_labeller(seed: int) -> None:
    """The most urgent need the state reports is exactly what the labeller acts on."""
    from domain.train.dataset import make_game_request

    rng = random.Random(seed)
    for _ in range(200):
        req, gold, dominant = make_game_request(rng)
        state = state_from_request(req)
        if gold.action in (Action.IDLE, Action.EXPLORE):
            assert not state["most_urgent_need_can_be_met_here"]
        else:
            assert state["most_urgent_need"] == dominant
            assert state["most_urgent_need_can_be_met_here"]


def test_to_laya_row_without_group_is_one_hot() -> None:
    req = _request([SceneObject(id="b1", type="bowl", distance=1.0)])
    row = to_laya_row(req, Action.EAT)
    assert row["gold"] == {QUESTION_ID: {"probabilities": {"EAT": 1.0}}}
    assert set(row) == {"state", "questions", "gold"}


def test_to_laya_row_spreads_gold_over_available_group_members() -> None:
    req = _request([SceneObject(id="b1", type="bowl", distance=1.0)])
    row = to_laya_row(req, Action.EAT, group={Action.EAT, Action.DRINK})
    assert row["gold"][QUESTION_ID]["probabilities"] == pytest.approx({"DRINK": 0.5, "EAT": 0.5})


def test_to_laya_row_group_must_contain_gold() -> None:
    req = _request([SceneObject(id="b1", type="bowl", distance=1.0)])
    with pytest.raises(ValueError, match="must contain"):
        to_laya_row(req, Action.EAT, group={Action.DRINK})


def test_label_group_covers_equivalents_and_fallbacks() -> None:
    from domain.models import InferenceResponse

    assert label_group(InferenceResponse(action=Action.EAT), "hunger") == {Action.EAT, Action.DRINK}
    assert label_group(InferenceResponse(action=Action.FETCH), "boredom") == {Action.PLAY, Action.FETCH}
    assert label_group(InferenceResponse(action=Action.IDLE), "hunger") == {Action.IDLE, Action.EXPLORE}
    assert label_group(InferenceResponse(action=Action.TOILET), "toilet") == {Action.TOILET}


def test_to_laya_row_rejects_unavailable_gold() -> None:
    with pytest.raises(ValueError, match="not available"):
        to_laya_row(_request([]), Action.EAT)


def test_generated_rows_are_always_valid() -> None:
    rng = random.Random(7)
    for _ in range(300):
        request, response, dom = make_labelled_request(rng)
        row = to_laya_row(request, response.action, group=label_group(response, dom))
        probs = row["gold"][QUESTION_ID]["probabilities"]
        assert set(probs) <= set(row["questions"][QUESTION_ID]["criteria"])
        assert sum(probs.values()) == pytest.approx(1.0)


def test_write_laya_jsonl_round_trips(tmp_path) -> None:
    rows = [to_laya_row(_request([SceneObject(id="p", type="pet", distance=1.0)]), Action.FOLLOW)]
    rows.append(to_laya_row(_request([]), Action.IDLE))
    out = tmp_path / "nested" / "train.jsonl"
    assert write_laya_jsonl(out, rows) == 2
    loaded = [json.loads(line) for line in out.read_text().splitlines()]
    assert loaded == rows
