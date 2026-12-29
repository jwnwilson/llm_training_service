"""Integration tests for the run management API endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from interactors.api.app import app
from adapters.database.uow import SQLAlchemyUnitOfWork
from interactors.api.deps import get_uow
from domain.models import RunConfig, RunStatus, TrainingModelConfig

_VALID_MODEL_CONFIG = TrainingModelConfig(
    name="test-model",
    description="",
    base_model="HuggingFaceTB/SmolLM2-360M",
    train_data="data/train.jsonl",
    eval_data="data/eval.jsonl",
    epochs=3,
    patience=2,
    warmup_ratio=0.05,
    remote_backend="local",
    skip_generate=False,
)


@pytest_asyncio.fixture
async def client(db_engine):
    def override_get_uow():
        uow = SQLAlchemyUnitOfWork(db_engine)
        with uow.transaction():
            yield uow

    app.dependency_overrides[get_uow] = override_get_uow

    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c, db_engine

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client_with_model(client):
    from sqlalchemy.orm import Session
    from adapters.database.model_store import SQLAlchemyModelStore
    from adapters.database.run_store import SQLAlchemyRunStore
    c, db_engine = client
    session = Session(db_engine)
    model = SQLAlchemyModelStore(session).create(_VALID_MODEL_CONFIG)
    session.commit()
    run_store = SQLAlchemyRunStore(session)
    yield c, model, run_store
    session.close()


@pytest_asyncio.fixture
async def client_with_model_and_dataset(client):
    """Like client_with_model but also exposes the dataset_store."""
    from sqlalchemy.orm import Session
    from adapters.database.model_store import SQLAlchemyModelStore
    from adapters.database.run_store import SQLAlchemyRunStore
    from adapters.database.dataset_store import SQLAlchemyDatasetStore
    c, db_engine = client
    session = Session(db_engine)
    model = SQLAlchemyModelStore(session).create(_VALID_MODEL_CONFIG)
    session.commit()
    run_store = SQLAlchemyRunStore(session)
    dataset_store = SQLAlchemyDatasetStore(session)
    yield c, model, run_store, dataset_store
    session.close()


class TestTriggerRun:
    def _connect_mock(self):
        mock_client = AsyncMock()
        mock_client.start_workflow = AsyncMock(return_value=MagicMock())
        return AsyncMock(return_value=mock_client), mock_client

    @pytest.mark.asyncio
    async def test_trigger_returns_run_id_and_workflow_id(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, _ = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post("/api/runs/trigger", json={"model_id": model.id})

        assert resp.status_code == 202
        body = resp.json()
        assert "run_id" in body
        assert "workflow_id" in body
        assert len(body["run_id"]) == 36  # UUID format

    @pytest.mark.asyncio
    async def test_trigger_creates_pending_run_in_db(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, _ = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post("/api/runs/trigger", json={"model_id": model.id})

        run_id = resp.json()["run_id"]
        run = run_store.get(run_id)
        assert run is not None
        assert run.status == RunStatus.PENDING
        assert run.model_id == model.id

    @pytest.mark.asyncio
    async def test_trigger_unknown_model_returns_404(self, client):
        c, _ = client
        resp = await c.post("/api/runs/trigger", json={"model_id": "no-such-model"})
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_trigger_with_name_persists_name_in_run(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, _ = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post(
                "/api/runs/trigger",
                json={"model_id": model.id, "name": "my-experiment"},
            )

        assert resp.status_code == 202
        run = run_store.get(resp.json()["run_id"])
        assert run is not None
        assert run.name == "my-experiment"

    @pytest.mark.asyncio
    async def test_trigger_without_name_stores_null(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, _ = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post("/api/runs/trigger", json={"model_id": model.id})

        assert resp.status_code == 202
        run = run_store.get(resp.json()["run_id"])
        assert run is not None
        assert run.name is None

    @pytest.mark.asyncio
    async def test_trigger_passes_model_config_to_workflow(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, mock_wf_client = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post("/api/runs/trigger", json={"model_id": model.id})

        assert resp.status_code == 202
        # ExperimentConfig is the second positional arg to start_workflow
        config = mock_wf_client.start_workflow.call_args[0][1]
        assert config.model_id == model.id
        assert config.model == model.base_model
        assert config.epochs == model.epochs
        assert config.skip_generate == model.skip_generate

    @pytest.mark.asyncio
    async def test_trigger_laya_model_runs_the_laya_pipeline(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, mock_wf_client = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post(
                "/api/runs/trigger",
                json={"model_id": model.id, "base_model": "laya-typed-decisions", "remote_backend": "runpod"},
            )

        assert resp.status_code == 202
        config = mock_wf_client.start_workflow.call_args[0][1]
        assert config.model == "laya-typed-decisions"
        assert config.model_kind == "laya"
        assert config.remote_backend == "runpod"
        run = run_store.get(resp.json()["run_id"])
        assert run.training_config["model_kind"] == "laya"

    @pytest.mark.asyncio
    async def test_trigger_llm_model_keeps_the_llm_pipeline(self, client_with_model):
        c, model, run_store = client_with_model
        connect_mock, mock_wf_client = self._connect_mock()

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post("/api/runs/trigger", json={"model_id": model.id})

        assert resp.status_code == 202
        assert mock_wf_client.start_workflow.call_args[0][1].model_kind == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend", ["local", "kaggle", "ssh"])
    async def test_trigger_laya_model_rejects_backends_that_cannot_train_it(self, client_with_model, backend):
        c, model, run_store = client_with_model
        connect_mock, mock_wf_client = self._connect_mock()

        with patch("temporalio.client.Client.connect", connect_mock):
            resp = await c.post(
                "/api/runs/trigger",
                json={"model_id": model.id, "base_model": "laya", "remote_backend": backend},
            )

        assert resp.status_code == 422
        assert "runpod" in resp.json()["detail"]
        mock_wf_client.start_workflow.assert_not_called()

    @pytest.mark.asyncio
    async def test_trigger_uses_train_dataset_key_for_eval_when_eval_dataset_id_omitted(
        self, client_with_model_and_dataset
    ):
        """Regression: when train_dataset_id is supplied but eval_dataset_id is not,
        ExperimentConfig.eval_data must equal the train dataset S3 key — not the
        model's stale local default ('data/eval.jsonl') which never exists in S3.

        This was the root cause of the K8s pod 404 on eval data download.
        """
        from domain.models import DatasetConfig, DatasetType

        c, model, run_store, dataset_store = client_with_model_and_dataset
        connect_mock, mock_wf_client = self._connect_mock()

        dataset = dataset_store.create(
            DatasetConfig(
                name="smoke-ds",
                dataset_type=DatasetType.TRAIN,
                key="dataset/abc123.jsonl",
                owner_id="integration-test-user",
            )
        )

        with (
            patch("temporalio.client.Client.connect", connect_mock),
            patch("pathlib.Path.mkdir"),
        ):
            resp = await c.post(
                "/api/runs/trigger",
                json={
                    "model_id": model.id,
                    "train_dataset_id": dataset.id,
                    # eval_dataset_id intentionally omitted
                    "skip_generate": True,
                    "remote_backend": "k8s",
                },
            )

        assert resp.status_code == 202
        config = mock_wf_client.start_workflow.call_args[0][1]
        assert config.train_data == "dataset/abc123.jsonl"
        assert config.eval_data == "dataset/abc123.jsonl", (
            "eval_data must fall back to the train dataset S3 key when "
            "eval_dataset_id is omitted — not the model's local 'data/eval.jsonl'"
        )


class TestListRuns:
    @pytest.mark.asyncio
    async def test_returns_empty_list_when_no_runs(self, client):
        c, _ = client
        resp = await c.get("/api/runs")
        assert resp.status_code == 200
        body = resp.json()
        assert body["items"] == []
        assert body["total"] == 0

    @pytest.mark.asyncio
    async def test_returns_all_runs(self, client_with_model):
        c, model, run_store = client_with_model
        from domain.models import RunConfig
        # Runs must carry the integration-test owner_id so they appear in the
        # filtered list (GET /api/runs uses owner_id from the auth token).
        run_store.create(RunConfig(model_id=model.id, workflow_id="wf-1", owner_id="integration-test-user"))
        run_store.create(RunConfig(model_id=model.id, workflow_id="wf-2", owner_id="integration-test-user"))

        resp = await c.get("/api/runs")
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 2


class TestGetRun:
    @pytest.mark.asyncio
    async def test_returns_run_by_id(self, client_with_model):
        c, model, run_store = client_with_model
        from domain.models import RunConfig
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-x"))

        resp = await c.get(f"/api/runs/{run.id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["id"] == run.id
        assert body["model_id"] == model.id

    @pytest.mark.asyncio
    async def test_returns_404_for_unknown_run(self, client):
        c, _ = client
        resp = await c.get("/api/runs/no-such-run")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_response_includes_name_field(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-named", name="labelled-run"))

        resp = await c.get(f"/api/runs/{run.id}")
        assert resp.status_code == 200
        assert resp.json()["name"] == "labelled-run"

    @pytest.mark.asyncio
    async def test_response_name_is_null_when_not_set(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-unnamed"))

        resp = await c.get(f"/api/runs/{run.id}")
        assert resp.status_code == 200
        assert resp.json()["name"] is None


class TestActivateRun:
    @pytest.mark.asyncio
    async def test_activates_completed_run_returns_200_with_run_record(self, client_with_model):
        """Activating a completed run returns 200 and the run record body."""
        c, model, run_store = client_with_model
        from domain.models import RunConfig
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-y"))
        run_store.update_status(run.id, RunStatus.COMPLETED)

        with (
            patch("interactors.temporal.activities._get_storage", return_value=MagicMock()),
            patch("adapters.inference.LlamaCppInferenceAdapter"),
            patch("interactors.api.deps.configure"),
        ):
            resp = await c.post(f"/api/runs/{run.id}/activate")

        assert resp.status_code == 200
        body = resp.json()
        assert body["id"] == run.id
        assert body["status"] == RunStatus.COMPLETED.value

    @pytest.mark.asyncio
    async def test_rejects_pending_run_with_409(self, client_with_model):
        c, model, run_store = client_with_model
        from domain.models import RunConfig
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-z"))
        # status is PENDING by default

        resp = await c.post(f"/api/runs/{run.id}/activate")
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_rejects_failed_run_with_409(self, client_with_model):
        c, model, run_store = client_with_model
        from domain.models import RunConfig
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-fail"))
        run_store.update_status(run.id, RunStatus.FAILED)

        resp = await c.post(f"/api/runs/{run.id}/activate")
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_returns_404_for_unknown_run(self, client):
        c, _ = client
        resp = await c.post("/api/runs/no-such-run/activate")
        assert resp.status_code == 404


class TestGetRunEvaluation:
    @pytest.mark.asyncio
    async def test_returns_404_for_unknown_run(self, client):
        c, _ = client
        resp = await c.get("/api/runs/does-not-exist/evaluation")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_returns_evaluation_without_report(self, client_with_model, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-1"))
        run_store.update_status(run.id, RunStatus.COMPLETED)
        run_store.update_eval(run.id, 0.95)

        resp = await c.get(f"/api/runs/{run.id}/evaluation")

        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == run.id
        assert body["status"] == RunStatus.COMPLETED.value
        assert body["eval_valid_pct"] == pytest.approx(0.95)
        assert body["quality_report"] is None

    @pytest.mark.asyncio
    async def test_returns_evaluation_with_report(self, client_with_model, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-2"))
        run_store.update_status(run.id, RunStatus.COMPLETED)
        run_store.update_eval(run.id, 0.97)

        report = {
            "per_stat_accuracy": {
                s: {"correct": 38, "total": 40, "accuracy": 0.95, "passed": True}
                for s in ["hunger", "boredom", "social", "tiredness", "toilet"]
            },
            "target_accuracy": {"correct": 18, "total": 20, "accuracy": 0.9, "passed": True},
            "priority_conflict": {"correct": 16, "total": 20, "accuracy": 0.8, "passed": True},
            "fallback_accuracy": {"correct": 19, "total": 20, "accuracy": 0.95, "passed": True},
            "action_distribution": {"EAT": 50, "SLEEP": 40},
            "max_action_share": 0.25,
            "passed": True,
        }
        report_dir = tmp_path / "data" / "workflow" / run.id
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "quality_report.json").write_text(json.dumps(report))

        resp = await c.get(f"/api/runs/{run.id}/evaluation")

        assert resp.status_code == 200
        body = resp.json()
        assert body["run_id"] == run.id
        assert body["status"] == RunStatus.COMPLETED.value
        assert body["eval_valid_pct"] == pytest.approx(0.97)
        assert body["quality_report"]["passed"] is True
        assert body["quality_report"]["per_stat_accuracy"]["hunger"]["correct"] == 38
        assert body["quality_report"]["action_distribution"]["EAT"] == 50


class TestCancelRun:
    def _cancel_mock(self):
        mock_handle = AsyncMock()
        mock_handle.cancel = AsyncMock()
        mock_client = AsyncMock()
        mock_client.get_workflow_handle = MagicMock(return_value=mock_handle)
        return AsyncMock(return_value=mock_client), mock_client, mock_handle

    @pytest.mark.asyncio
    async def test_cancel_active_run_returns_204(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-cancel-1"))
        run_store.update_status(run.id, RunStatus.RUNNING)
        connect_mock, _, _ = self._cancel_mock()

        with patch("temporalio.client.Client.connect", connect_mock):
            resp = await c.post(f"/api/runs/{run.id}/cancel")

        assert resp.status_code == 204

    @pytest.mark.asyncio
    async def test_cancel_updates_status_to_cancelled(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-cancel-2"))
        run_store.update_status(run.id, RunStatus.TRAINING)
        connect_mock, _, _ = self._cancel_mock()

        with patch("temporalio.client.Client.connect", connect_mock):
            await c.post(f"/api/runs/{run.id}/cancel")

        updated = run_store.get(run.id)
        assert updated.status == RunStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_cancel_calls_temporal_cancel(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-cancel-3"))
        run_store.update_status(run.id, RunStatus.GENERATING)
        connect_mock, mock_client, mock_handle = self._cancel_mock()

        with patch("temporalio.client.Client.connect", connect_mock):
            await c.post(f"/api/runs/{run.id}/cancel")

        mock_client.get_workflow_handle.assert_called_once_with("wf-cancel-3")
        mock_handle.cancel.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancel_unknown_run_returns_404(self, client):
        c, _ = client
        resp = await c.post("/api/runs/no-such-run/cancel")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_cancel_completed_run_returns_409(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-cancel-5"))
        run_store.update_status(run.id, RunStatus.COMPLETED)

        resp = await c.post(f"/api/runs/{run.id}/cancel")

        assert resp.status_code == 409
        assert "cannot be cancelled" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_cancel_already_cancelled_run_returns_409(self, client_with_model):
        c, model, run_store = client_with_model
        run = run_store.create(RunConfig(model_id=model.id, workflow_id="wf-cancel-6"))
        run_store.update_status(run.id, RunStatus.CANCELLED)

        resp = await c.post(f"/api/runs/{run.id}/cancel")

        assert resp.status_code == 409
