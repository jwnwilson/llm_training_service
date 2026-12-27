"""Convert pet decision examples into Laya typed-decision rows.

Laya is a non-autoregressive decision model: it takes a state and typed questions and
returns a probability for each option. The pet's brain is one question, ``action``, whose
options are the actions available in the scene. Rows follow the ``laya.train.finetune``
JSONL layout ``{"state": ..., "questions": ..., "gold": ...}``.

The labeller picks one action at random from an equivalence group (EAT/DRINK, PLAY/FETCH,
SOCIAL/FOLLOW) and IDLE/EXPLORE is decided by tick parity, which the state does not carry.
A hard label would make the best possible exact-match accuracy about 77%, so each row's gold
is a probability distribution over its group instead. Accuracy is then scored as "the top
option is in the group".

Pure domain logic, no I/O except ``write_laya_jsonl``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from domain.actions import Action
from domain.models import InferenceRequest
from domain.pet_actions import available_actions

QUESTION_ID = "action"

ACTION_DESCRIPTIONS: dict[Action, str] = {
    Action.EAT: "eat from a bowl, when hungry",
    Action.DRINK: "drink from a bowl, when thirsty",
    Action.PLAY: "play with a toy, when bored",
    Action.FETCH: "fetch a toy, when bored",
    Action.SLEEP: "sleep in a bed, when tired",
    Action.SOCIAL: "interact with the player or another pet, when lonely",
    Action.FOLLOW: "follow the player or another pet, when lonely",
    Action.TOILET: "go to the toilet, when the toilet need is high",
    Action.IDLE: "do nothing, when no need is urgent or no target exists",
    Action.EXPLORE: "wander to explore, when no need is urgent or no target exists",
}

QUESTION_INSTRUCTIONS = (
    "Pet brain. Pick the best action for the highest stat, using the closest valid target."
)


def state_from_request(request: InferenceRequest) -> dict[str, Any]:
    """Serialise the pet's stats and scene objects as the Laya state."""
    stats = request.pet_stats
    return {
        "stats": {
            "hunger": stats.hunger,
            "boredom": stats.boredom,
            "social": stats.social,
            "toilet": stats.toilet,
            "tiredness": stats.tiredness,
        },
        "scene": [
            {"id": o.id, "type": o.type, "distance": o.distance}
            for o in sorted(request.scene.objects, key=lambda o: o.distance)
        ],
    }


def question_for(request: InferenceRequest) -> dict[str, Any]:
    """The single typed ``action`` question, with the scene's available actions as options."""
    options = available_actions(request)
    return {
        QUESTION_ID: {
            "type": "choice",
            "instructions": QUESTION_INSTRUCTIONS,
            "criteria": {a.value: ACTION_DESCRIPTIONS[a] for a in options},
        }
    }


def to_laya_row(
    request: InferenceRequest, gold: Action, group: Iterable[Action] | None = None
) -> dict[str, Any]:
    """Build one Laya training row.

    ``group`` is the set of actions the labeller could equally have chosen for this request
    (it must contain ``gold``). Gold is spread uniformly over the group members that are
    available in the scene. Without a group the row is a hard one-hot label.
    Raises ValueError if the gold action is not available.
    """
    available = set(available_actions(request))
    if gold not in available:
        raise ValueError(f"gold action {gold.value} is not available in this scene")
    members = {gold} if group is None else set(group)
    if gold not in members:
        raise ValueError("group must contain the gold action")
    members = sorted((a for a in members if a in available), key=lambda a: a.value)
    share = 1.0 / len(members)
    return {
        "state": state_from_request(request),
        "questions": question_for(request),
        "gold": {QUESTION_ID: {"probabilities": {a.value: share for a in members}}},
    }


def write_laya_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows as JSONL and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
