"""ROS-61 scene comparison: SmolLM default vs Laya (LAYA_INFERENCE_ENABLED=true) on the same scenes.

Run from the main worktree with PYTHONPATH=src:
    PYTHONPATH=src python scene_compare.py --n 100 --seed 61 --laya-url http://127.0.0.1:8081 \
        --smol-model /tmp/laya-model/SmolLM2-135M-Instruct-Q8_0.gguf --out results.jsonl

Both paths are the same classes the FastAPI lifespan configures: LlamaCppInferenceAdapter
(flag off) and build_laya_adapter (flag on). Each scene is sent to both adapters.
Laya fallbacks are counted from the adapter's own warning logs (transport / HTTP / parse
failures and disallowed actions), because the adapter returns IDLE for them too.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter

from adapters.inference import LlamaCppInferenceAdapter
from domain.models import InferenceRequest, PetStats, SceneData, SceneObject
from interactors.api.pet_inference import build_laya_adapter

TYPES = ["bowl", "bed", "toy", "player", "pet"]


class _Counter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.fallbacks: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.fallbacks.append(record.getMessage())


def make_scene(rng: random.Random, i: int) -> InferenceRequest:
    stats = PetStats(**{k: round(rng.random(), 2) for k in ["hunger", "boredom", "social", "toilet", "tiredness"]})
    objects: list[SceneObject] = []
    for t in TYPES:
        if rng.random() < 0.45:
            for j in range(rng.randint(1, 2)):
                objects.append(
                    SceneObject(id=f"{t}-{j}", type=t, distance=round(rng.uniform(0.5, 10.0), 2))
                )
    return InferenceRequest(scene=SceneData(objects=objects, tick=i), pet_stats=stats)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--laya-url", required=True)
    p.add_argument("--smol-model", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    handler = _Counter()
    logging.getLogger("adapters.inference_laya").addHandler(handler)
    logging.basicConfig(level=logging.ERROR)

    smol = LlamaCppInferenceAdapter(model_path=args.smol_model)
    laya = build_laya_adapter({"LAYA_INFERENCE_URL": args.laya_url})

    rng = random.Random(args.seed)
    agree = 0
    laya_idle = 0
    laya_fallback_logs = 0
    rows = []
    for i in range(args.n):
        req = make_scene(rng, i)
        before = len(handler.fallbacks)
        s = smol.infer(req)
        l = laya.infer(req)
        new_fallbacks = handler.fallbacks[before:]
        fell_back = bool(new_fallbacks)
        laya_fallback_logs += fell_back
        if l.action.value == "IDLE":
            laya_idle += 1
        match = s.action == l.action
        agree += match
        row = {
            "scene": i,
            "objects": [f"{o.type}:{o.distance}" for o in req.scene.objects],
            "stats": req.pet_stats.model_dump(),
            "smol_action": s.action.value,
            "smol_target": s.target_object_id,
            "laya_action": l.action.value,
            "laya_target": l.target_object_id,
            "laya_confidence": l.confidence,
            "agree": match,
            "laya_fallback": fell_back,
            "laya_fallback_reason": new_fallbacks[0] if fell_back else None,
        }
        rows.append(row)
        print(json.dumps(row))

    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "n": args.n,
        "seed": args.seed,
        "agreement": round(agree / args.n, 4),
        "agree_count": agree,
        "laya_idle": laya_idle,
        "laya_fallbacks_logged": laya_fallback_logs,
        "smol_actions": dict(Counter(r["smol_action"] for r in rows)),
        "laya_actions": dict(Counter(r["laya_action"] for r in rows)),
    }
    print("SUMMARY " + json.dumps(summary))
    with open(args.out + ".summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
