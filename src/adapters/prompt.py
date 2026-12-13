"""Prompt builder and response parser for the LLM inference adapter."""

from __future__ import annotations

import json
import random
import re

from domain.models import InferenceRequest, InferenceResponse
from domain.pet_actions import available_actions as _available_actions

_GUIDE = (
    "Guide: hunger→EAT/DRINK(bowl) | tiredness→SLEEP(bed) | "
    "boredom→PLAY/FETCH(toy) | social→SOCIAL/FOLLOW(player,pet) | toilet→TOILET"
)


def build_prompt(request: InferenceRequest, rng: random.Random | None = None) -> str:
    """Build a compact prompt string for the LLM from an InferenceRequest.

    Stats are sorted highest-first so the dominant need is immediately visible.
    The rule and stat→action guide are stated explicitly so small models don't
    need to infer them. Scene objects are sorted nearest-first so the closest
    valid target is easy to read. Available actions are shuffled to prevent the
    model from learning a position bias (e.g. always picking the first action).
    """
    stats = request.pet_stats

    stat_dict = {
        "hunger": stats.hunger,
        "boredom": stats.boredom,
        "social": stats.social,
        "toilet": stats.toilet,
        "tiredness": stats.tiredness,
    }
    sorted_stats = sorted(stat_dict.items(), key=lambda x: -x[1])
    stats_parts = [
        f"{name}={value:.2f}" + (" (highest)" if i == 0 else "")
        for i, (name, value) in enumerate(sorted_stats)
    ]
    stats_str = ", ".join(stats_parts)

    sorted_objects = sorted(request.scene.objects, key=lambda o: o.distance)
    if sorted_objects:
        obj_parts = [f"{o.type}(id={o.id},dist={o.distance:.1f})" for o in sorted_objects]
        scene_str = ", ".join(obj_parts)
    else:
        scene_str = "empty"

    actions = _available_actions(request)
    if rng is not None:
        rng.shuffle(actions)
    else:
        random.shuffle(actions)
    actions_str = ", ".join(a.value for a in actions)

    prompt = (
        f"Pet brain. Pick best action for highest stat. Use closest valid target.\n"
        f"Stats: {stats_str}\n"
        f"{_GUIDE}\n"
        f"Scene: {scene_str}\n"
        f"Actions: {actions_str}\n"
        f"JSON:"
    )
    return prompt


def parse_response(raw: str) -> InferenceResponse:
    """Extract and validate an InferenceResponse JSON object from raw LLM output.

    Primary path: find and parse the first complete JSON object.
    Fallback path: if the JSON was truncated (e.g. model hit max_tokens before
    closing '}'), extract "action" and "target_object_id" via regex so a valid
    response can still be returned instead of falling back to IDLE.

    Raises ValueError if neither path succeeds.
    """
    # Primary: find a complete JSON object (opening and closing braces present).
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return InferenceResponse.model_validate(data)
        except (json.JSONDecodeError, Exception) as exc:
            raise ValueError(f"JSON found but invalid: {exc}") from exc

    # Fallback: truncated output — extract fields individually.
    action_match = re.search(r'"action"\s*:\s*"([A-Z]+)"', raw)
    if not action_match:
        raise ValueError(f"No JSON object found in response: {raw!r}")

    data: dict = {"action": action_match.group(1)}
    target_match = re.search(r'"target_object_id"\s*:\s*"([^"]+)"', raw)
    if target_match:
        data["target_object_id"] = target_match.group(1)

    try:
        return InferenceResponse.model_validate(data)
    except Exception as exc:
        raise ValueError(f"Partial response extraction failed: {exc}") from exc
