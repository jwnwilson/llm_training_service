"""Tests for the LAYA_INFERENCE_ENABLED flag on the pet's POST /infer (ROS-61).

The flag defaults to off. The lifespan branch is exercised by its decision function, and the
route is driven through the adapter the lifespan would configure.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from adapters.auth.fake import FakeAuthAdapter
from adapters.inference_laya import LayaInferenceAdapter
from domain.actions import Action
from domain.models import InferenceResponse
from interactors.api.app import app
from interactors.api.deps import clear_adapter, clear_auth, configure, configure_auth
from interactors.api.pet_inference import build_laya_adapter, laya_inference_enabled

LAYA_URL = "http://laya.test"
HEADERS = {"Authorization": "Bearer test-token"}
BODY = {
    "scene": {
        "objects": [{"id": "bowl-1", "type": "bowl", "distance": 2.0}],
        "tick": 1,
    },
    "pet_stats": {"hunger": 0.9, "tiredness": 0.1, "boredom": 0.1, "social": 0.1, "toilet": 0.1},
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("LAYA_INFERENCE_ENABLED", raising=False)
    monkeypatch.delenv("LAYA_INFERENCE_URL", raising=False)
    monkeypatch.delenv("INFERENCE_DISABLED", raising=False)
    configure_auth(FakeAuthAdapter())
    yield
    clear_adapter()
    clear_auth()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def _laya_configured(handler) -> None:
    """Install a Laya adapter backed by a mocked llama-server, as lifespan does when the flag is on."""
    configure(LayaInferenceAdapter(LAYA_URL, client=httpx.Client(transport=httpx.MockTransport(handler))))


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused")


def _eat_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={"answers": {"action": {"type": "choice", "choice": "EAT", "probabilities": {"EAT": 0.8, "IDLE": 0.2}}}},
    )


# --- flag parsing -----------------------------------------------------------


def test_flag_is_off_when_unset() -> None:
    assert laya_inference_enabled({}) is False


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_flag_stays_off_for_anything_but_a_truthy_value(value: str) -> None:
    assert laya_inference_enabled({"LAYA_INFERENCE_ENABLED": value}) is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_flag_turns_on_for_truthy_values(value: str) -> None:
    assert laya_inference_enabled({"LAYA_INFERENCE_ENABLED": value}) is True


def test_build_laya_adapter_uses_configured_url() -> None:
    adapter = build_laya_adapter({"LAYA_INFERENCE_URL": "http://laya:8080/"})
    assert isinstance(adapter, LayaInferenceAdapter)
    assert adapter._base_url == "http://laya:8080"


def test_build_laya_adapter_without_url_answers_idle_without_network() -> None:
    result = build_laya_adapter({}).infer(_pet_request())
    assert result.action is Action.IDLE


# --- flag off: old path -----------------------------------------------------


def test_flag_off_route_answers_from_the_smollm_adapter(client) -> None:
    """With the flag off the lifespan configures LlamaCppInferenceAdapter, and /infer returns its answer."""
    assert laya_inference_enabled({}) is False
    smollm = MagicMock()
    smollm.infer.return_value = InferenceResponse(action=Action.DRINK)
    configure(smollm)

    resp = client.post("/infer", json=BODY, headers=HEADERS)

    assert resp.status_code == 200
    assert resp.json()["action"] == "DRINK"
    smollm.infer.assert_called_once()


# --- flag on: Laya adapter ----------------------------------------------------


def test_flag_on_route_answers_from_laya(client) -> None:
    _laya_configured(_eat_reply)

    resp = client.post("/infer", json=BODY, headers=HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert body["action"] == "EAT"
    assert body["target_object_id"] == "bowl-1"


def test_flag_on_sends_the_request_to_laya_systemone(client) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return _eat_reply(request)

    _laya_configured(handler)
    client.post("/infer", json=BODY, headers=HEADERS)

    assert seen["path"] == "/v1/systemone"
    assert "state" in seen["body"] and "questions" in seen["body"]


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500, text="boom"),
        lambda request: httpx.Response(200, json={"unexpected": True}),
        lambda request: httpx.Response(200, json={"answers": {"action": {"choice": "FLY", "probabilities": {"FLY": 1.0}}}}),
        lambda request: httpx.Response(200, json={"answers": {"action": {"choice": "PLAY", "probabilities": {"PLAY": 1.0}}}}),
        _refuse,
    ],
    ids=["http-500", "bad-json-shape", "unknown-action", "action-not-in-scene", "connection-refused"],
)
def test_flag_on_any_laya_failure_returns_idle(client, handler) -> None:
    _laya_configured(handler)

    resp = client.post("/infer", json=BODY, headers=HEADERS)

    assert resp.status_code == 200
    assert resp.json()["action"] == "IDLE"


def test_flag_on_without_url_returns_idle(client, monkeypatch) -> None:
    monkeypatch.setenv("LAYA_INFERENCE_ENABLED", "true")
    assert laya_inference_enabled(os.environ) is True
    configure(build_laya_adapter(os.environ))

    resp = client.post("/infer", json=BODY, headers=HEADERS)

    assert resp.status_code == 200
    assert resp.json()["action"] == "IDLE"


def _pet_request():
    from domain.models import InferenceRequest, PetStats, SceneData

    return InferenceRequest(
        scene=SceneData(objects=[], tick=0),
        pet_stats=PetStats(hunger=0.9, boredom=0.1, social=0.1, toilet=0.1, tiredness=0.1),
    )


# --- real lifespan startup ----------------------------------------------------


def _startup_env(monkeypatch, tmp_path) -> None:
    """Environment the real lifespan needs: a temp SQLite DB, no S3, mock pods, auth disabled."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'startup.db'}")
    monkeypatch.setenv("K8S_MOCK", "true")
    monkeypatch.setenv("AUTH_DISABLED", "true")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.gguf"))
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("MODEL_S3_KEY", raising=False)


def test_lifespan_with_flag_off_serves_infer_from_smollm(monkeypatch, tmp_path) -> None:
    """Starting the real app with the flag unset: SmolLM is loaded and /infer answers from it."""
    _startup_env(monkeypatch, tmp_path)
    smollm_cls = MagicMock()
    smollm_cls.return_value.infer.return_value = InferenceResponse(action=Action.DRINK)
    laya_spy = MagicMock(side_effect=build_laya_adapter)

    with patch("adapters.inference.LlamaCppInferenceAdapter", smollm_cls), patch(
        "interactors.api.pet_inference.build_laya_adapter", laya_spy
    ):
        with TestClient(app) as client:
            resp = client.post("/infer", json=BODY, headers=HEADERS)

    smollm_cls.assert_called_once_with(model_path=str(tmp_path / "model.gguf"))
    laya_spy.assert_not_called()
    assert resp.status_code == 200
    assert resp.json()["action"] == "DRINK"


def test_lifespan_with_flag_on_serves_infer_from_laya(monkeypatch, tmp_path) -> None:
    _startup_env(monkeypatch, tmp_path)
    monkeypatch.setenv("LAYA_INFERENCE_ENABLED", "true")
    monkeypatch.setenv("LAYA_INFERENCE_URL", LAYA_URL)
    smollm_cls = MagicMock()
    laya_spy = MagicMock(side_effect=build_laya_adapter)
    real_client = httpx.Client(transport=httpx.MockTransport(_eat_reply))

    def laya_with_mock_transport(env):
        return LayaInferenceAdapter(env["LAYA_INFERENCE_URL"], client=real_client)

    laya_spy.side_effect = laya_with_mock_transport
    with patch("adapters.inference.LlamaCppInferenceAdapter", smollm_cls), patch(
        "interactors.api.pet_inference.build_laya_adapter", laya_spy
    ):
        with TestClient(app) as client:
            resp = client.post("/infer", json=BODY, headers=HEADERS)

    smollm_cls.assert_not_called()
    laya_spy.assert_called_once()
    assert resp.json()["action"] == "EAT"
