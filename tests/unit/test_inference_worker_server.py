"""The inference worker must keep answering /health while a slow /infer is running.

A blocking llama.cpp call on the event loop starved the k8s readiness probe (1s timeout),
so the pod dropped out of its Service under load and the proxy returned 502s.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.asyncio

from domain.actions import Action
from domain.models import InferenceResponse

SERVER = Path(__file__).resolve().parents[2] / "docker" / "inference" / "server.py"
INFER_SECONDS = 1.0

REQUEST = {
    "scene": {"objects": [{"type": "bowl", "id": "bowl-1", "distance": 1.0}], "tick": 1},
    "pet_stats": {"hunger": 0.9, "boredom": 0.1, "social": 0.1, "toilet": 0.1, "tiredness": 0.1},
}


class _SlowAdapter:
    """Stands in for llama.cpp: a CPU-bound call that blocks its thread."""

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.started = threading.Event()
        self.finished = threading.Event()
        self._guard = threading.Lock()

    def infer(self, request):  # noqa: ANN001
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.started.set()
        time.sleep(INFER_SECONDS)
        with self._guard:
            self.active -= 1
        self.finished.set()
        return InferenceResponse(action=Action.EAT, target_object_id="bowl-1")


@pytest.fixture
def worker():
    spec = importlib.util.spec_from_file_location("inference_worker_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._adapter = _SlowAdapter()
    yield module
    sys.modules.pop(spec.name, None)


def _client(module) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=module.app), base_url="http://worker")


async def test_health_stays_responsive_during_infer(worker) -> None:
    async with _client(worker) as client:
        infer = asyncio.create_task(client.post("/infer", json=REQUEST))
        adapter = worker._adapter
        while not adapter.started.is_set():  # if the loop is blocked, this only resumes after infer ends
            await asyncio.sleep(0.01)

        health = await client.get("/health")

        assert health.status_code == 200
        assert not adapter.finished.is_set(), "/health was only answered after the slow /infer finished"
        assert (await infer).json()["action"] == "EAT"


async def test_concurrent_infers_do_not_overlap(worker) -> None:
    async with _client(worker) as client:
        results = await asyncio.gather(*(client.post("/infer", json=REQUEST) for _ in range(3)))

    assert [r.status_code for r in results] == [200, 200, 200]
    assert worker._adapter.max_active == 1
