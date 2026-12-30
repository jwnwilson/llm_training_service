"""The pet's top-level POST /infer: served by the local SmolLM adapter the lifespan configures.

Trained models (including Laya) are served per inference instance via
/api/inferences/{id}/infer; see tests/integration/test_inferences_api.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from adapters.auth.fake import FakeAuthAdapter
from domain.actions import Action
from domain.models import InferenceResponse
from interactors.api.app import app
from interactors.api.deps import clear_adapter, clear_auth, configure, configure_auth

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
    monkeypatch.delenv("INFERENCE_DISABLED", raising=False)
    configure_auth(FakeAuthAdapter())
    yield
    clear_adapter()
    clear_auth()


def test_route_answers_from_the_configured_adapter() -> None:
    smollm = MagicMock()
    smollm.infer.return_value = InferenceResponse(action=Action.DRINK)
    configure(smollm)

    resp = TestClient(app, raise_server_exceptions=False).post("/infer", json=BODY, headers=HEADERS)

    assert resp.status_code == 200
    assert resp.json()["action"] == "DRINK"
    smollm.infer.assert_called_once()


def test_lifespan_serves_infer_from_smollm(monkeypatch, tmp_path) -> None:
    """Starting the real app loads SmolLM from MODEL_PATH and /infer answers from it."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'startup.db'}")
    monkeypatch.setenv("K8S_MOCK", "true")
    monkeypatch.setenv("AUTH_DISABLED", "true")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.gguf"))
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("MODEL_S3_KEY", raising=False)
    smollm_cls = MagicMock()
    smollm_cls.return_value.infer.return_value = InferenceResponse(action=Action.DRINK)

    with patch("adapters.inference.LlamaCppInferenceAdapter", smollm_cls):
        with TestClient(app) as client:
            resp = client.post("/infer", json=BODY, headers=HEADERS)

    smollm_cls.assert_called_once_with(model_path=str(tmp_path / "model.gguf"))
    assert resp.status_code == 200
    assert resp.json()["action"] == "DRINK"
