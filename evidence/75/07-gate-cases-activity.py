"""ROS-75 gate cases at the export_activity level (ROS-60). Scratch file for evidence, not committed."""
import json
from unittest.mock import MagicMock, patch

import pytest
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from adapters.storage.local import LocalStorageAdapter
from interactors.temporal.activities import configure_storage, export_activity
from interactors.temporal.activities import ExportConfig  # noqa: F401  (re-exported in module)
from tests.unit.test_temporal_activities import _fake_upload_model

ENV = ActivityEnvironment()
KEY = "workflow/r1/checkpoint/laya_eval.json"


@pytest.fixture()
def st():
    storage = MagicMock(spec=LocalStorageAdapter)
    configure_storage(storage)
    with patch("adapters.storage.upload_model", side_effect=_fake_upload_model) as up:
        storage.mock_upload_model = up
        yield storage


def _set(st, text):
    st.read_text.side_effect = lambda key, **_: text if key == KEY else ""


def _laya(st):
    return ENV.run(export_activity, __import__("interactors.temporal.activities", fromlist=["x"]).ExportConfig(
        gguf_output="data/workflow/r1/model.gguf", pipeline_run_id="r1", model_name="pet", model_kind="laya"))


@pytest.mark.asyncio
async def test_a_missing_laya_eval_json_blocks(st):
    _set(st, "")
    with patch("domain.train.export.export") as ex:
        with pytest.raises(ApplicationError, match="Laya eval step has not run"):
            await _laya(st)
    ex.assert_not_called(); st.mock_upload_model.assert_not_called()


@pytest.mark.asyncio
async def test_b_group_accuracy_below_085_blocks(st):
    _set(st, json.dumps({"group_accuracy": 0.849, "ece": 0.10, "n_rows": 10}))
    with patch("domain.train.export.export") as ex:
        with pytest.raises(ApplicationError, match="Laya gate not passed"):
            await _laya(st)
    ex.assert_not_called(); st.mock_upload_model.assert_not_called()


@pytest.mark.asyncio
async def test_c_ece_above_015_blocks(st):
    _set(st, json.dumps({"group_accuracy": 0.95, "ece": 0.151, "n_rows": 10}))
    with patch("domain.train.export.export") as ex:
        with pytest.raises(ApplicationError, match="Laya gate not passed"):
            await _laya(st)
    ex.assert_not_called(); st.mock_upload_model.assert_not_called()


@pytest.mark.asyncio
async def test_d_both_pass_proceeds_at_boundary(st):
    _set(st, json.dumps({"group_accuracy": 0.85, "ece": 0.15, "n_rows": 10}))
    with patch("domain.train.export.export") as ex:
        res = await _laya(st)
    ex.assert_called_once(); assert res.path == "model/runs/r1/pet.gguf.gz"


@pytest.mark.asyncio
async def test_e_smollm_unaffected(st):
    with patch("domain.train.export.export") as ex:
        res = await ENV.run(export_activity, __import__("interactors.temporal.activities", fromlist=["x"]).ExportConfig(
            gguf_output="data/workflow/r1/model.gguf", pipeline_run_id="r1", model_name="pet"))
    ex.assert_called_once(); st.read_text.assert_not_called(); assert res.path == "model/runs/r1/pet.gguf.gz"
