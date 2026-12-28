#!/bin/bash
# usage: part1_run.sh <label> <port> [extra env assignments...]
# Runs the app from /tmp/llm-main (origin/main 8f2a377), flag handling per extra env args.
LABEL=$1; PORT=$2; shift 2
OUT=/tmp/roster-laya-evidence/$LABEL
mkdir -p $OUT
TMPDB=$(mktemp -d)/app.db
cd /tmp/llm-main
env -u LAYA_INFERENCE_ENABLED -u LAYA_INFERENCE_URL -u INFERENCE_DISABLED -u AWS_S3_BUCKET \
  DATABASE_URL=sqlite:///$TMPDB K8S_MOCK=true AUTH_DISABLED=true MODEL_PATH=/tmp/laya-model/SmolLM2-135M-Instruct-Q8_0.gguf \
  PYTHONPATH=src "$@" \
  .venv/bin/python -m uvicorn interactors.api.app:app --host 127.0.0.1 --port $PORT > $OUT/server.log 2>&1 &
PID=$!
for i in $(seq 1 60); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; sleep 1; done
{
echo "== GET /health"; curl -s -i http://127.0.0.1:$PORT/health; echo
echo "== POST /infer (scene 1)"; curl -s -i -X POST http://127.0.0.1:$PORT/infer -H 'Content-Type: application/json' -d @/tmp/roster-laya-evidence/infer_body.json; echo
echo "== POST /infer (scene 2)"; curl -s -i -X POST http://127.0.0.1:$PORT/infer -H 'Content-Type: application/json' -d @/tmp/roster-laya-evidence/infer_body2.json; echo
} > $OUT/curl.txt 2>&1
kill $PID; wait $PID 2>/dev/null
echo "server stopped" >> $OUT/curl.txt
