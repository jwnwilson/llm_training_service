"""Which base models are Laya decision models, and what kind of model a base model trains.

A model's kind follows from its base model, so it needs no column of its own and reaches every
compute backend through the training job's MODEL setting. Laya base models are named by the
checkpoint aliases ``laya.train.finetune`` resolves itself (``laya`` is the English encoder).

Pure domain logic, no I/O.
"""

from __future__ import annotations

from typing import Literal

ModelKind = Literal["llm", "laya"]

# Base checkpoint aliases understood by the ``laya`` package, in the order the UI offers them.
LAYA_BASE_MODELS: tuple[str, ...] = ("laya-typed-decisions", "laya", "laya-multilingual")
DEFAULT_LAYA_BASE_MODEL = "laya-typed-decisions"

# Compute backends whose jobs write the checkpoint (and laya_eval.json) to the run's S3
# prefix. Fine-tuning a ~400M-parameter encoder wants a GPU: runpod or vastai in practice.
LAYA_BACKENDS: frozenset[str] = frozenset({"runpod", "vastai", "k8s"})


def is_laya_model(base_model: str) -> bool:
    """True when ``base_model`` names a Laya checkpoint."""
    return base_model.strip().lower() in LAYA_BASE_MODELS


def model_kind(base_model: str) -> ModelKind:
    """``"laya"`` for Laya base models, ``"llm"`` for every causal LM."""
    return "laya" if is_laya_model(base_model) else "llm"
