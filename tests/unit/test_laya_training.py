"""Training a Laya model through the normal pipeline: kind detection, rows, trainer, export, pods."""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from domain.laya_models import LAYA_BACKENDS, LAYA_BASE_MODELS, is_laya_model, model_kind
from domain.models import TrainingModel


# ── model kind ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", [*LAYA_BASE_MODELS, " Laya-Typed-Decisions "])
def test_laya_base_models_are_laya(name):
    assert is_laya_model(name)
    assert model_kind(name) == "laya"


@pytest.mark.parametrize("name", ["HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B", "", "laya-unknown"])
def test_other_base_models_are_llms(name):
    assert not is_laya_model(name)
    assert model_kind(name) == "llm"


def test_training_model_exposes_its_kind_in_the_api_payload():
    now = datetime.now(timezone.utc)
    laya = TrainingModel(id="1", name="brain", base_model="laya", created_at=now, updated_at=now)
    smol = TrainingModel(id="2", name="smol", created_at=now, updated_at=now)

    assert laya.model_dump()["model_kind"] == "laya"
    assert smol.model_dump()["model_kind"] == "llm"
    # Round-tripping a dump (which carries the computed field) must still validate.
    assert TrainingModel.model_validate(laya.model_dump()).model_kind == "laya"


def test_laya_backends_are_the_s3_backed_job_runners():
    assert LAYA_BACKENDS == {"runpod", "vastai", "k8s"}


# ── dataset rows ────────────────────────────────────────────────────────────


def test_generate_laya_writes_valid_stratified_rows(tmp_path):
    from domain.train.dataset import generate_laya, invalid_laya_rows

    assert generate_laya(tmp_path, train_size=50, eval_size=10, seed=1)

    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert len(train) == 50
    assert invalid_laya_rows(train) == []
    golds = [row["gold"]["action"]["probabilities"] for row in train]
    # Equivalence groups spread gold over several options (EAT/DRINK, IDLE/EXPLORE, ...).
    assert any(len(g) > 1 for g in golds)
    assert len((tmp_path / "eval.jsonl").read_text().splitlines()) == 10


def test_generate_laya_rows_are_mostly_game_like():
    import random as _random
    from domain.train.dataset import generate_laya_rows

    rows = generate_laya_rows(400, _random.Random(5))
    assert len(rows) == 400
    # Ties and near-ties are common in play, so the rows must include them.
    def gap(row):
        top, second = list(row["state"]["needs"].values())[:2]
        return top - second
    close = [r for r in rows if gap(r) < 0.1]
    assert len(close) > len(rows) * 0.2


def test_game_requests_look_like_the_aipet_scene():
    import random as _random
    from domain.train.dataset import make_game_request

    rng = _random.Random(9)
    for _ in range(200):
        req, _, _ = make_game_request(rng)
        assert all(0.0 <= o.distance <= 30.0 for o in req.scene.objects)
        world = {o.id for o in req.scene.objects if o.type in ("bowl", "bed", "toy")}
        assert world <= {"bowl_01", "bed_01", "toy_01"}


def test_invalid_laya_rows_explains_each_problem():
    from domain.train.dataset import invalid_laya_rows

    good = {"questions": {"action": {"criteria": {"EAT": "", "IDLE": ""}}}, "gold": {"action": {"probabilities": {"EAT": 1.0}}}}
    off_menu = {"questions": {"action": {"criteria": {"IDLE": ""}}}, "gold": {"action": {"probabilities": {"EAT": 1.0}}}}
    bad_sum = {"questions": {"action": {"criteria": {"EAT": ""}}}, "gold": {"action": {"probabilities": {"EAT": 0.5}}}}

    problems = invalid_laya_rows([good, off_menu, bad_sum, {"state": {}}])

    assert [p.split(":")[0] for p in problems] == ["row 1", "row 2", "row 3"]


# ── trainer ─────────────────────────────────────────────────────────────────


def test_split_holdout_is_seeded_and_disjoint():
    from domain.train.laya_trainer import split_holdout

    rows = [{"i": i} for i in range(200)]
    train, held = split_holdout(rows, seed=3)

    assert len(held) == 20 and len(train) == 180
    assert {r["i"] for r in train}.isdisjoint({r["i"] for r in held})
    assert split_holdout(rows, seed=3) == (train, held)


def test_split_holdout_refuses_too_few_rows():
    from domain.train.laya_trainer import split_holdout

    with pytest.raises(ValueError, match="need at least 40"):
        split_holdout([{"i": i} for i in range(39)])


@pytest.fixture
def fake_laya(monkeypatch):
    """A stand-in ``laya`` package: finetune writes a checkpoint, agents always answer EAT."""
    calls: dict = {}

    def finetune(data, model_dir, output_dir, config=None, device="auto"):
        calls["finetune"] = {"data": data, "model_dir": model_dir, "config": config, "device": device}
        out = Path(output_dir)
        (out / "encoder").mkdir(parents=True, exist_ok=True)
        (out / "encoder" / "config.json").write_text("{}")
        (out / "rl_agent_config.json").write_text("{}")
        (out / "checkpoint_latest").mkdir(exist_ok=True)
        return {"train_report": {"after": {"ece": 0.05}}}

    class TrainConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    agent = MagicMock()
    agent.system_one.return_value = {"answers": {"action": {"probabilities": {"EAT": 0.9, "IDLE": 0.1}}}}
    laya_mod = types.ModuleType("laya")
    laya_mod.load = MagicMock(return_value=agent)
    train_mod = types.ModuleType("laya.train")
    train_mod.finetune = finetune
    train_mod.TrainConfig = TrainConfig
    laya_mod.train = train_mod
    monkeypatch.setitem(sys.modules, "laya", laya_mod)
    monkeypatch.setitem(sys.modules, "laya.train", train_mod)
    return calls


def _rows(n: int, gold: dict) -> list[dict]:
    return [
        {"state": {"i": i}, "questions": {"action": {"criteria": {"EAT": "", "IDLE": ""}}}, "gold": {"action": {"probabilities": gold}}}
        for i in range(n)
    ]


def test_train_laya_fine_tunes_on_the_training_split_and_scores_the_holdout(tmp_path, fake_laya):
    from domain.train.laya_trainer import train_laya

    data = tmp_path / "train.jsonl"
    rows = _rows(150, {"EAT": 0.5, "DRINK": 0.5}) + _rows(50, {"IDLE": 1.0})
    data.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "checkpoint"

    summary = train_laya(data, "laya-typed-decisions", out, epochs=2, progress_path=tmp_path / "progress.json")

    call = fake_laya["finetune"]
    assert call["model_dir"] == "laya-typed-decisions"
    assert call["config"].epochs == 2
    assert len(Path(call["data"]).read_text().splitlines()) == 180
    assert len(Path(call["config"].eval_data).read_text().splitlines()) == 20
    # The agent always answers EAT: right for EAT/DRINK rows, wrong for IDLE rows.
    written = json.loads((out / "laya_eval.json").read_text())
    assert written == summary
    assert summary["n_rows"] == 20 and summary["ece"] == 0.05
    assert 0.0 < summary["group_accuracy"] < 1.0
    assert not (out / "checkpoint_latest").exists()
    assert json.loads((tmp_path / "progress.json").read_text())["fraction"] == 0.8


def test_run_trains_laya_base_models_with_the_laya_trainer(tmp_path):
    from domain.train.run import TrainRunConfig, run

    storage = MagicMock()
    storage.download.side_effect = lambda key, dest: Path(dest).write_text("{}")

    def fake_train_laya(train_data, base_model, output_dir, epochs, progress_path):
        (output_dir / "rl_agent_config.json").write_text("{}")

    config = TrainRunConfig(run_id="r", storage_prefix="workflow/r", train_key="k", model="laya", epochs=3, patience=1, warmup_ratio=0.1)
    with (
        patch("domain.train.laya_trainer.train_laya", side_effect=fake_train_laya) as laya_train,
        patch("domain.train.trainer.train") as llm_train,
    ):
        run(storage, config, tmp_path, progress_poll_interval=60)

    laya_train.assert_called_once()
    assert laya_train.call_args.kwargs["base_model"] == "laya"
    assert laya_train.call_args.kwargs["epochs"] == 3
    llm_train.assert_not_called()
    storage.upload_directory.assert_called_once_with(tmp_path / "checkpoint", "workflow/r/checkpoint")


def test_run_keeps_training_causal_lms_with_the_hf_trainer(tmp_path):
    from domain.train.run import TrainRunConfig, run

    storage = MagicMock()

    def fake_train(**kwargs):
        (Path(kwargs["output_dir"]) / "config.json").write_text("{}")

    config = TrainRunConfig(
        run_id="r", storage_prefix="workflow/r", train_key="k", model="HuggingFaceTB/SmolLM2-360M",
        epochs=1, patience=1, warmup_ratio=0.1,
    )
    with (
        patch("domain.train.trainer.train", side_effect=fake_train) as llm_train,
        patch("domain.train.laya_trainer.train_laya") as laya_train,
    ):
        run(storage, config, tmp_path, progress_poll_interval=60)

    llm_train.assert_called_once()
    laya_train.assert_not_called()


# ── export ──────────────────────────────────────────────────────────────────


def _laya_checkpoint(path: Path) -> Path:
    (path / "encoder").mkdir(parents=True)
    (path / "encoder" / "config.json").write_text("{}")
    (path / "rl_agent_config.json").write_text("{}")
    return path


def test_is_laya_checkpoint(tmp_path):
    from domain.train.export import is_laya_checkpoint

    assert is_laya_checkpoint(_laya_checkpoint(tmp_path / "laya"))
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "config.json").write_text("{}")
    assert not is_laya_checkpoint(tmp_path / "hf")


def test_export_laya_converts_straight_to_q8_0(tmp_path):
    from domain.train.export import export_laya

    checkpoint = _laya_checkpoint(tmp_path / "ckpt")
    converter = tmp_path / "llama.cpp-laya"
    converter.mkdir()
    (converter / "convert_hf_to_gguf.py").write_text("")
    out = tmp_path / "model.gguf"

    def fake_run(cmd, **_):
        out.write_bytes(b"GGUF")
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("domain.train.export.subprocess.run", side_effect=fake_run) as run:
        export_laya(checkpoint, out, converter)

    cmd = run.call_args.args[0]
    assert cmd[1:] == [str(converter / "convert_hf_to_gguf.py"), str(checkpoint), "--outfile", str(out), "--outtype", "q8_0"]


def test_export_laya_requires_the_converter_and_a_laya_checkpoint(tmp_path):
    from domain.train.export import export_laya

    with pytest.raises(RuntimeError, match="converter not found"):
        export_laya(_laya_checkpoint(tmp_path / "ckpt"), tmp_path / "m.gguf", tmp_path / "missing")
    converter = tmp_path / "conv"
    converter.mkdir()
    (converter / "convert_hf_to_gguf.py").write_text("")
    (tmp_path / "hf").mkdir()
    with pytest.raises(RuntimeError, match="not a Laya checkpoint"):
        export_laya(tmp_path / "hf", tmp_path / "m.gguf", converter)


def test_export_job_routes_laya_checkpoints_to_the_laya_converter(tmp_path):
    from domain.train.export_job import ExportJobConfig, run_export

    storage = MagicMock()

    def download_laya_checkpoint(prefix, dest):
        (Path(dest) / "encoder").mkdir(parents=True, exist_ok=True)
        (Path(dest) / "encoder" / "config.json").write_text("{}")
        (Path(dest) / "rl_agent_config.json").write_text("{}")

    storage.download_directory.side_effect = download_laya_checkpoint

    def fake_export_laya(checkpoint, output, converter_dir):
        output.write_bytes(b"GGUF")

    config = ExportJobConfig(
        run_id="r", storage_prefix="workflow/r", checkpoint_s3_prefix="workflow/r/checkpoint/",
        gguf_s3_key="model/runs/r/brain.gguf", laya_converter_dir=Path("/conv"),
    )
    with (
        patch("domain.train.export.export_laya", side_effect=fake_export_laya) as laya_export,
        patch("domain.train.export.export") as llm_export,
    ):
        run_export(storage, config, tmp_path / "work")

    assert laya_export.call_args.kwargs["converter_dir"] == Path("/conv")
    llm_export.assert_not_called()
    storage.upload.assert_called_once()
    assert storage.upload.call_args.args[1] == "model/runs/r/brain.gguf"


def test_remote_worker_passes_the_laya_converter_dir(monkeypatch):
    from interactors.cli.training import remote_worker

    monkeypatch.setenv("CHECKPOINT_S3_PREFIX", "workflow/r/checkpoint/")
    monkeypatch.setenv("GGUF_S3_KEY", "model/x.gguf")
    monkeypatch.setenv("LLAMA_CPP_LAYA_DIR", "/opt/laya-conv")
    with patch("domain.train.export_job.run_export") as run_export:
        remote_worker._run_export(MagicMock(), "r", "workflow/r")

    assert run_export.call_args.args[1].laya_converter_dir == Path("/opt/laya-conv")


# ── inference pods ──────────────────────────────────────────────────────────


def _pod_adapter():
    from adapters.compute.k8s.adapter import K8sPodAdapter

    adapter = K8sPodAdapter.__new__(K8sPodAdapter)
    adapter._core = MagicMock()
    return adapter


def test_laya_pods_fetch_the_gguf_then_serve_it_with_llama_server(monkeypatch):
    from adapters.compute.k8s.adapter import DEFAULT_LAYA_SERVER_IMAGE

    monkeypatch.delenv("LAYA_SERVER_IMAGE", raising=False)
    adapter = _pod_adapter()
    with patch("adapters.compute.k8s.adapter.k8s_client") as k8s:
        adapter.create_pod("inference-abc", "m1", "model/runs/r/brain.gguf", model_kind="laya")

    containers = {c.kwargs["name"]: c.kwargs for c in k8s.V1Container.call_args_list}
    assert set(containers) == {"fetch-model", "laya-server"}
    assert containers["laya-server"]["image"] == DEFAULT_LAYA_SERVER_IMAGE
    args = containers["laya-server"]["args"]
    assert args[:2] == ["-m", "/models/model.gguf"]
    # The whole decision input must fit one physical batch.
    assert args[args.index("-b") + 1] == "2048" and args[args.index("-ub") + 1] == "2048"
    assert "s3://${AWS_S3_BUCKET}/${GGUF_PATH}" in containers["fetch-model"]["args"][0]
    gguf_env = [c.kwargs["value"] for c in k8s.V1EnvVar.call_args_list if c.kwargs.get("name") == "GGUF_PATH"]
    assert gguf_env == ["model/runs/r/brain.gguf"]
    pod_spec = k8s.V1PodSpec.call_args.kwargs
    assert len(pod_spec["init_containers"]) == 1 and len(pod_spec["volumes"]) == 1


def test_llm_pods_still_run_the_inference_worker(monkeypatch):
    monkeypatch.setenv("INFERENCE_WORKER_IMAGE", "worker:1")
    adapter = _pod_adapter()
    with patch("adapters.compute.k8s.adapter.k8s_client") as k8s:
        adapter.create_pod("inference-abc", "m1", "model/x.gguf")

    containers = [c.kwargs for c in k8s.V1Container.call_args_list]
    assert [c["name"] for c in containers] == ["inference-worker"]
    assert containers[0]["image"] == "worker:1"
    assert "init_containers" not in k8s.V1PodSpec.call_args.kwargs
