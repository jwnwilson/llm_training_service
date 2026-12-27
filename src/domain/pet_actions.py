"""Pet action availability rules, shared by the prompt builder and the Laya decision rows.

Pure domain logic: which actions the pet may choose given the objects in its scene.
"""

from __future__ import annotations

from domain.actions import Action
from domain.models import InferenceRequest

# Actions that are always available regardless of scene contents.
ALWAYS_AVAILABLE: frozenset[Action] = frozenset({Action.TOILET, Action.IDLE, Action.EXPLORE})

# Mapping from action → object types that must be present in the scene.
ACTION_REQUIRES: dict[Action, frozenset[str]] = {
    Action.EAT: frozenset({"bowl"}),
    Action.DRINK: frozenset({"bowl"}),
    Action.PLAY: frozenset({"toy"}),
    Action.FETCH: frozenset({"toy"}),
    Action.SLEEP: frozenset({"bed"}),
    Action.SOCIAL: frozenset({"player", "pet"}),
    Action.FOLLOW: frozenset({"player", "pet"}),
}


def available_actions(request: InferenceRequest) -> list[Action]:
    """Return the actions available given the objects present in the scene, in enum order."""
    present_types = {obj.type for obj in request.scene.objects}
    available: list[Action] = []
    for action in Action:
        required = ACTION_REQUIRES.get(action, frozenset())
        if action in ALWAYS_AVAILABLE or required & present_types:
            available.append(action)
    return available
