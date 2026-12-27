"""Feature flag choosing the pet's /infer backend (ROS-61).

``LAYA_INFERENCE_ENABLED`` defaults to off, so SmolLM via LlamaCppInferenceAdapter stays the
default and the /infer contract is unchanged. When on, /infer is answered by the Laya
llama-server at ``LAYA_INFERENCE_URL``.
"""

from __future__ import annotations

from collections.abc import Mapping

from adapters.inference_laya import LayaInferenceAdapter

LAYA_FLAG = "LAYA_INFERENCE_ENABLED"
LAYA_URL = "LAYA_INFERENCE_URL"
_TRUTHY = ("1", "true", "yes", "on")


def laya_inference_enabled(env: Mapping[str, str]) -> bool:
    """True only when the flag is explicitly set to a truthy value. Unset means off."""
    return env.get(LAYA_FLAG, "").strip().lower() in _TRUTHY


def build_laya_adapter(env: Mapping[str, str]) -> LayaInferenceAdapter:
    """Adapter for the Laya llama-server. An unset URL makes every call return IDLE."""
    return LayaInferenceAdapter(base_url=env.get(LAYA_URL, ""))
