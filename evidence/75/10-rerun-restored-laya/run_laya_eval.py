"""ROS-75: run the real laya eval activity body against the restored Laya server (llama-server :8081).

Eval rows come from the repo's own labeller (make_labelled_request + label_group + to_laya_row).
train_report.json has no 'after.ece': laya's fine-tune report is not available here, so the
ECE gate input is NOT fabricated. The activity must fail closed.
"""
import json, random, sys
from pathlib import Path
from domain.laya_decisions import to_laya_row, write_laya_jsonl
from domain.train.dataset import make_labelled_request, label_group
from interactors.temporal import activities as acts
from adapters.storage.local import LocalStorageAdapter

rng = random.Random(75)
rows = []
for _ in range(100):
    req, resp, dominant = make_labelled_request(rng)
    rows.append(to_laya_row(req, resp.action, group=label_group(resp, dominant)))
RUN = "ros75run" + "0" * 24
eval_key = "dataset/runs/ros75/eval.jsonl"
storage = LocalStorageAdapter()
acts.configure_storage(storage)
tmp = Path("scratch"); tmp.mkdir(exist_ok=True)
write_laya_jsonl(tmp / "eval.jsonl", rows)
storage.upload(tmp / "eval.jsonl", eval_key)
ckpt = Path("data/workflow") / RUN / "checkpoint"; ckpt.mkdir(parents=True, exist_ok=True)
(ckpt / "train_report.json").write_text(json.dumps({"before": {"ece": 0.3}}))  # no 'after' -> no gate ECE
print("rows", len(rows), "groups_sample", rows[0]["gold"])
try:
    acts._run_laya_eval_sync(acts.LayaEvalConfig(run_id=RUN, eval_key=eval_key))
    print("ACTIVITY OK")
except Exception as e:
    print("ACTIVITY RAISED", type(e).__name__, str(e)[:300])
print("laya_eval.json present:", (ckpt / "laya_eval.json").exists())
