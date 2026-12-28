"""ROS-75 output validity: Laya /infer answers per scene, checked against the scene.

Run with PYTHONPATH=src from the main checkout, with scene_compare.py alongside it.
Each Laya answer is checked for: action is allowed in the scene; target_object_id is null for
target-less actions, otherwise an id in the scene of a type the action needs; confidence is
in [0, 1]. Fallbacks come from the Laya adapter's warning logs and are counted separately
from model IDLE choices.
"""
import argparse, json, logging, random
from collections import Counter

from domain.pet_actions import ACTION_REQUIRES, available_actions
from interactors.api.pet_inference import build_laya_adapter
from scene_compare import make_scene, _Counter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=75)
    p.add_argument("--laya-url", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    h = _Counter()
    logging.getLogger("adapters.inference_laya").addHandler(h)
    logging.basicConfig(level=logging.ERROR)
    laya = build_laya_adapter({"LAYA_INFERENCE_URL": a.laya_url})
    rng = random.Random(a.seed)
    rows, problems = [], []
    kinds = Counter()
    for i in range(a.n):
        req = make_scene(rng, i)
        before = len(h.fallbacks)
        r = laya.infer(req)
        fb = h.fallbacks[before:]
        ids = {o.id: o.type for o in req.scene.objects}
        errs = []
        if fb:
            kind = "fallback_idle"
        elif r.action.value == "IDLE":
            kind = "model_idle"
        else:
            kind = "model_action"
        if not fb:
            if r.action not in available_actions(req):
                errs.append("action not allowed in scene")
            need = ACTION_REQUIRES.get(r.action)
            if need:
                if r.target_object_id not in ids:
                    errs.append("target id not in scene")
                elif ids[r.target_object_id] not in need:
                    errs.append("target type not valid for action")
            elif r.target_object_id is not None:
                errs.append("target given for target-less action")
            if r.confidence is not None and not (0.0 <= r.confidence <= 1.0):
                errs.append("confidence out of range")
        kinds[kind] += 1
        if errs:
            problems.append({"scene": i, "errors": errs})
        rows.append({"scene": i, "kind": kind, "fallback_reason": fb[0] if fb else None,
                     "action": r.action.value, "target": r.target_object_id,
                     "confidence": r.confidence, "errors": errs})
    with open(a.out, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    summary = {"n": a.n, "seed": a.seed, "kinds": dict(kinds), "validity_errors": len(problems),
               "problems": problems[:20], "actions": dict(Counter(x["action"] for x in rows))}
    print("SUMMARY " + json.dumps(summary))
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
