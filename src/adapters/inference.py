"""LlamaCpp-backed inference adapter implementing InferencePort."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from domain.actions import Action
from domain.models import InferenceRequest, InferenceResponse
from domain.ports import InferencePort
from adapters.prompt import build_prompt, parse_response

if TYPE_CHECKING:
    import llama_cpp as _llama_cpp

log = logging.getLogger(__name__)

# GBNF grammar that forces the sampler to emit a valid InferenceResponse JSON.
# Each optional field appears AT MOST ONCE, preventing the model from looping on
# repeated keys (e.g. ,"confidence":0.90,"confidence":0.90,...) until max_tokens.
_RESPONSE_GBNF = (
    'root ::= "{" ws "\\"stat\\"" ws ":" ws stat-val ws "," ws "\\"action\\"" ws ":" ws action-val target-part confidence-part ws "}"\n'
    "ws ::= [ \\t\\n]*\n"
    'stat-val ::= "\\"hunger\\"" | "\\"tiredness\\"" | "\\"boredom\\"" | "\\"social\\"" | "\\"toilet\\""\n'
    'action-val ::= "\\"EAT\\"" | "\\"DRINK\\"" | "\\"PLAY\\"" | "\\"FETCH\\"" | "\\"SLEEP\\"" | "\\"SOCIAL\\"" | "\\"FOLLOW\\"" | "\\"TOILET\\"" | "\\"IDLE\\"" | "\\"EXPLORE\\""\n'
    'target-part ::= (ws "," ws "\\"target_object_id\\"" ws ":" ws (id-str | "null"))?\n'
    'confidence-part ::= (ws "," ws "\\"confidence\\"" ws ":" ws number)?\n'
    'id-str ::= "\\"" [-a-zA-Z0-9_]* "\\""\n'
    'number ::= [0-9]+ ("." [0-9]+)?\n'
)

# Actions that require a target object and the scene types they must come from.
_ACTION_TARGET_TYPES: dict[Action, set[str]] = {
    Action.EAT: {"bowl"},
    Action.DRINK: {"bowl"},
    Action.PLAY: {"toy"},
    Action.FETCH: {"toy"},
    Action.SLEEP: {"bed"},
    Action.SOCIAL: {"player", "pet"},
    Action.FOLLOW: {"player", "pet"},
}


def _import_llama_cpp() -> Any:
    try:
        import llama_cpp
        return llama_cpp
    except ImportError as exc:
        raise ImportError(
            "llama-cpp-python is not installed. "
            "Install it with: pip install 'llm-api[inference]'"
        ) from exc


class LlamaCppInferenceAdapter(InferencePort):
    """InferencePort implementation backed by a GGUF-quantised model via llama-cpp-python.

    The model is loaded lazily on the first call to ``infer`` so that
    construction is cheap and test set-up does not require a real model file.
    """

    def __init__(self, model_path: str, context_size: int = 512) -> None:
        self._model_path = model_path
        self._context_size = context_size
        self._llm: Any = None
        self._grammar: Any = None
        self._llama_cpp: Any = None

    def _get_llama_cpp(self) -> Any:
        if self._llama_cpp is None:
            self._llama_cpp = _import_llama_cpp()
            try:
                self._grammar = self._llama_cpp.LlamaGrammar.from_string(_RESPONSE_GBNF)
            except Exception as exc:
                log.warning("Grammar-constrained sampling unavailable: %s", exc)
                self._grammar = None
        return self._llama_cpp

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> Any:
        """Instantiate and return the Llama model (called once, lazily)."""
        import os
        llama_cpp = self._get_llama_cpp()
        # Inference is serialised by the semaphore in the route, so use all cores.
        # Allow override via N_THREADS env var for tuning on target hardware.
        n_threads = int(os.getenv("N_THREADS", "") or os.cpu_count() or 4)
        log.info("Loading GGUF model from %s (n_threads=%d)", self._model_path, n_threads)
        return llama_cpp.Llama(
            model_path=self._model_path,
            n_ctx=self._context_size,
            n_threads=n_threads,
            n_batch=512,
            use_mlock=False,
            verbose=True,
        )

    def _get_llm(self) -> Any:
        if self._llm is None:
            self._llm = self._load_model()
        return self._llm

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Eagerly load the model into RAM. No-op if already loaded."""
        self._get_llm()

    def release(self) -> None:
        """Drop the in-memory model, freeing RAM."""
        self._llm = None

    def _ensure_target(self, response: InferenceResponse, request: InferenceRequest) -> InferenceResponse:
        """Guarantee the response's target is a valid object in the scene, or None.

        - Actions that take no target (TOILET, IDLE, EXPLORE) always return None.
        - Actions that need an object: if the model's target is a scene object of a
          satisfying type, keep it; otherwise replace it with the closest such object.
        - If the scene has no such object, the action cannot be performed, so IDLE.

        A target id that is not in the scene (e.g. SmolLM's "1" for scene objects
        "bed-1" and "player-1") is never returned.
        """
        required_types = _ACTION_TARGET_TYPES.get(response.action)
        if not required_types:
            if response.target_object_id is None:
                return response
            return response.model_copy(update={"target_object_id": None})

        valid_ids = {o.id for o in request.scene.objects if o.type in required_types}
        if response.target_object_id in valid_ids:
            return response

        candidates = [o for o in request.scene.objects if o.type in required_types]
        if not candidates:
            log.warning(
                "Model chose %s but the scene has no matching object; returning IDLE",
                response.action.value,
            )
            return InferenceResponse(action=Action.IDLE, target_object_id=None)
        closest = min(candidates, key=lambda o: o.distance)
        return InferenceResponse(
            action=response.action,
            target_object_id=closest.id,
            confidence=response.confidence,
        )

    # ------------------------------------------------------------------
    # InferencePort implementation
    # ------------------------------------------------------------------

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        """Run inference and return a structured response.

        On any recoverable error (model loading failure, malformed output, etc.)
        a warning is logged and ``InferenceResponse(action=Action.IDLE)`` is
        returned so the pet remains in a safe, neutral state.
        """
        fallback = InferenceResponse(action=Action.IDLE, target_object_id=None)

        try:
            prompt = build_prompt(request)
            llm = self._get_llm()
            completion: Any = llm(
                prompt,
                max_tokens=48,  # JSON response is always <48 tokens
                temperature=0.1,
                stop=["```", "\n\n"],
                grammar=self._grammar,
            )
            log.info(f"LLM Response: {completion}")
            raw_text: str = completion["choices"][0]["text"]
            response = parse_response(raw_text)
            return self._ensure_target(response, request)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Inference failed, returning IDLE fallback. Reason: %s",
                exc,
                exc_info=True,
            )
            return fallback
