"""ROS-75 Temporal e2e: drive ExportWorkflow through a real Temporal server + worker for the Laya gate cases."""
import asyncio, json, uuid, sys
from pathlib import Path
from temporalio.client import Client, WorkflowFailureError
from interactors.temporal.workflows import ExportWorkflow, ExportWorkflowConfig
from interactors.temporal.worker import TASK_QUEUE

CASES = [
    ("A_laya_missing_eval",   "laya", None),
    ("B_laya_acc_0.849",      "laya", {"group_accuracy": 0.849, "ece": 0.10, "n_rows": 100}),
    ("C_laya_ece_0.151",      "laya", {"group_accuracy": 0.90, "ece": 0.151, "n_rows": 100}),
    ("D_laya_boundary_pass",  "laya", {"group_accuracy": 0.85, "ece": 0.15, "n_rows": 100}),
    ("E_laya_malformed_json", "laya", "NOT-JSON"),
    ("F_smollm_no_gate",      "",     None),
]

async def main():
    client = await Client.connect("localhost:7233")
    out = []
    for name, kind, eval_payload in CASES:
        run_id = uuid.uuid4().hex
        ckpt = Path("data/workflow") / run_id / "checkpoint"
        ckpt.mkdir(parents=True, exist_ok=True)
        if eval_payload is not None:
            (ckpt / "laya_eval.json").write_text(eval_payload if isinstance(eval_payload, str) else json.dumps(eval_payload))
        cfg = ExportWorkflowConfig(run_id=run_id, checkpoint_path=f"workflow/{run_id}/checkpoint/",
                                   model_kind=kind, gguf_output="models/model.gguf")
        rec = {"case": name, "run_id": run_id, "model_kind": kind,
               "laya_eval": None if eval_payload is None else eval_payload}
        try:
            res = await client.execute_workflow(ExportWorkflow.run, cfg,
                                                id=f"ros75-{name}-{run_id[:8]}", task_queue=TASK_QUEUE)
            rec["outcome"] = "COMPLETED"; rec["detail"] = str(res)
        except WorkflowFailureError as e:
            rec["outcome"] = "FAILED"
            c = e.cause
            rec["detail"] = (str(c.cause) if getattr(c, "cause", None) else str(c))[:400]
        out.append(rec)
        print(json.dumps(rec), flush=True)
    Path("results.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")

asyncio.run(main())
