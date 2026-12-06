"""Unit tests for adapters/inference_laya.py against a mocked llama-server."""

from __future__ import annotations

import json

import httpx
import pytest

from adapters.inference_laya import LayaInferenceAdapter
from domain.actions import Action
from domain.models import InferenceRequest, PetStats, SceneData, SceneObject

URL = "http://laya.test"


def _request(objects: list[SceneObject]) -> InferenceRequest:
    return InferenceRequest(
        scene=SceneData(objects=objects, tick=0),
        pet_stats=PetStats(hunger=0.9, boredom=0.1, social=0.1, toilet=0.1, tiredness=0.1),
    )


def _adapter(handler) -> LayaInferenceAdapter:
    return LayaInferenceAdapter(URL, client=httpx.Client(transport=httpx.MockTransport(handler)))


def _reply(choice: str, probs: dict[str, float]):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"answers": {"action": {"type": "choice", "choice": choice, "probabilities": probs}}})

    return handler


def test_posts_state_and_available_options_to_systemone() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"answers": {"action": {"choice": "IDLE", "probabilities": {"IDLE": 1.0}}}})

    _adapter(handler).infer(_request([SceneObject(id="b1", type="bowl", distance=2.0)]))
    assert seen["path"] == "/v1/systemone"
    assert set(seen["body"]["questions"]["action"]["criteria"]) >= {"EAT", "DRINK", "IDLE", "EXPLORE"}
    assert seen["body"]["state"]["stats"]["hunger"] == pytest.approx(0.9)


def test_top_option_maps_to_nearest_target() -> None:
    req = _request([SceneObject(id="far", type="bowl", distance=9.0), SceneObject(id="near", type="bowl", distance=1.0)])
    result = _adapter(_reply("EAT", {"EAT": 0.7, "IDLE": 0.3})).infer(req)
    assert result.action is Action.EAT
    assert result.target_object_id == "near"
    assert result.confidence == pytest.approx(0.7)


def test_action_without_target_has_no_target_id() -> None:
    result = _adapter(_reply("TOILET", {"TOILET": 0.6, "IDLE": 0.4})).infer(_request([]))
    assert result.action is Action.TOILET
    assert result.target_object_id is None


def test_http_error_falls_back_to_idle() -> None:
    adapter = _adapter(lambda r: httpx.Response(500, text="boom"))
    assert adapter.infer(_request([])).action is Action.IDLE


def test_unparseable_reply_falls_back_to_idle() -> None:
    adapter = _adapter(lambda r: httpx.Response(200, json={"unexpected": True}))
    assert adapter.infer(_request([])).action is Action.IDLE


def test_option_not_allowed_by_scene_falls_back_to_idle() -> None:
    result = _adapter(_reply("EAT", {"EAT": 1.0})).infer(_request([]))
    assert result.action is Action.IDLE


def test_connection_error_falls_back_to_idle() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert _adapter(handler).infer(_request([])).action is Action.IDLE
