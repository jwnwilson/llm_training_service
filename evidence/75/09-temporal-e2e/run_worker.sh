cd /tmp/roster-temporal-e2e
export PYTHONPATH=/tmp/llm-main-75/src TEMPORAL_HOST=localhost:7233 DATABASE_URL=sqlite:////tmp/roster-temporal-e2e/app.db K8S_MOCK=true AUTH_DISABLED=true
exec /Users/noel/projects/llm_api/.venv/bin/python -m interactors.temporal.worker
