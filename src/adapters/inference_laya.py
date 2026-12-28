"""Laya decision-model adapter implementing InferencePort.

Calls llama.cpp's ``/v1/systemone`` endpoint (llama-server serving a Laya GGUF). The pet's
``action`` question is answered with per-option probabilities; the adapter takes the top
option, chooses the nearest scene object of the type that action needs, and returns the
usual InferenceResponse. Any transport or parsing failure returns IDLE, as the other
adapters do.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import httpx

from domain.actions import Action
from domain.laya_decisions import QUESTION_ID, question_for, state_from_request
from domain.models import InferenceRequest, InferenceResponse
from domain.pet_actions import ACTION_REQUIRES, available_actions
from domain.ports import InferencePort

log = logging.getLogger(__name__)

_IDLE = InferenceResponse(action=Action.IDLE, target_object_id=None)


def _nearest_target(request: InferenceRequest, action: Action) -> str | None:
    """The closest scene object of a type the action needs, or None if the action needs none."""
    required = ACTION_REQUIRES.get(action)
    if not required:
        return None
    candidates = [o for o in request.scene.objects if o.type in required]
    if not candidates:
        return None
    return min(candidates, key=lambda o: o.distance).id


class LayaInferenceAdapter(InferencePort):
    """InferencePort backed by a llama-server instance serving a Laya GGUF."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 2.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def _body(self, request: InferenceRequest) -> dict[str, Any]:
        return {"state": state_from_request(request), "questions": question_for(request)}

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        # Every failure, including scene handling, falls back to IDLE by contract.
        try:
            resp = self._client.post(f"{self._base_url}/v1/systemone", json=self._body(request))
            resp.raise_for_status()
            answer = resp.json()["answers"][QUESTION_ID]
            choice = answer["choice"]
            confidence = float(answer["probabilities"][choice])
            action = Action(choice)

            if action not in available_actions(request):
                log.warning("Laya chose %s, which the scene does not allow; returning IDLE", action.value)
                return _IDLE

            return InferenceResponse(
                action=action,
                target_object_id=_nearest_target(request, action),
                confidence=round(confidence, 4),
            )
        except Exception as exc:  # noqa: BLE001 - any failure falls back to IDLE by contract
            log.warning("Laya inference failed, returning IDLE fallback. Reason: %s", exc)
            return _IDLE


def systemone_action_probabilities(client: httpx.Client, base_url: str, row: Mapping[str, Any]) -> dict[str, float]:
    """Per-option probabilities for the ``action`` question of one Laya eval row.

    Unlike ``LayaInferenceAdapter.infer`` this raises on failure: an eval must not fall back to
    IDLE, or a broken server would score as a model.
    """
    resp = client.post(
        f"{base_url.rstrip('/')}/v1/systemone",
        json={"state": row["state"], "questions": row["questions"]},
    )
    resp.raise_for_status()
    return dict(resp.json()["answers"][QUESTION_ID]["probabilities"])
