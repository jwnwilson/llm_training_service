import json, random, collections
import httpx
from domain.laya_decisions import to_laya_row
from domain.train.dataset import make_labelled_request, label_group
from domain.train.laya_gate import group_accuracy, MIN_GROUP_ACCURACY
from adapters.inference_laya import systemone_action_probabilities
rng = random.Random(75)
rows = []
for _ in range(100):
    req, resp, dominant = make_labelled_request(rng)
    rows.append(to_laya_row(req, resp.action, group=label_group(resp, dominant)))
preds, errs = [], []
with httpx.Client(timeout=30.0) as c:
    for r in rows:
        try:
            preds.append(systemone_action_probabilities(c, "http://127.0.0.1:8081", r))
        except Exception as e:
            errs.append(str(e)[:120]); preds.append({})
top = collections.Counter(max(p, key=p.get) if p else "NONE" for p in preds)
ok = [(r,p) for r,p in zip(rows,preds) if p]
acc = group_accuracy([r for r,_ in ok], [p for _,p in ok])
summary = {"n": len(rows), "scored": len(ok), "http_errors": len(errs),
           "group_accuracy_on_scored": round(acc, 4), "gate_min": MIN_GROUP_ACCURACY,
           "meets_accuracy_half_of_gate": acc >= MIN_GROUP_ACCURACY,
           "laya_top_choices": dict(top)}
print(json.dumps(summary, indent=1))
json.dump(summary, open("group_accuracy_summary.json","w"), indent=1)
