KUBECONFIG  ?= ~/.kube/config.yaml
MODEL_PATH  ?= models/model.gguf
CHECKPOINT  ?= models/checkpoints
HOST        ?= 0.0.0.0
PORT        ?= 8000
DATA_DIR    ?= data
OUTPUT_DIR  ?= models/checkpoints
IMAGE       ?= aipet-llm
RPI_HOST    ?= raspberrypi.local

EXPERIMENT      ?= aipet-v3
EPOCHS          ?= 5
PATIENCE        ?= 3
REMOTE_BACKEND  ?= kaggle
REMOTE_RUN_ID   ?=
MODEL           ?= HuggingFaceTB/SmolLM2-1.7B
# MODEL           ?= HuggingFaceTB/SmolLM2-360M
FAST_MODEL      ?= HuggingFaceTB/SmolLM2-135M
FAST_DATA_DIR   ?= data/fast
GITHUB_REPO     ?= jwnwilson/llm_training_service
TF_DIR          ?= infra/terraform
TF_BOOTSTRAP_DIR ?= infra/terraform/bootstrap

.PHONY: serve ui dev sync test test-unit test-integration test-cli test-all smoke-test smoke-test-k8s smoke-test-kaggle smoke-test-vastai smoke-test-runpod data data-fast train train-fast evaluate evaluate-gguf evaluate-remote export export-remote evaluate-export-remote infer setup-llama docker-build docker-run docker-export docker-deploy temporal-up temporal-down temporal-worker temporal-trigger temporal-trigger-fast kaggle-train runpod-train vastai-train db-migrate db-revision seed-models tf-setup tf-init tf-plan tf-apply tf-deploy tf-output set-kaggle-secrets aws-env upload-test-model help

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

.venv:
	uv sync --extra dev --extra inference --reinstall-package kaggle

sync: ## Install / sync all dependencies including dev groups
	uv sync --extra dev --extra inference --reinstall-package kaggle

ui: ## Start the UI dev server (Vite, http://localhost:5173)
	cd ui && npm run dev

dev: .venv ## Start all local dev services: Temporal, API, worker, and UI (Ctrl-C stops all)
	docker compose up temporal temporal-db temporal-ui -d
	@echo "Temporal ready. Starting API, worker, and UI — Ctrl-C to stop all\n"
	@trap 'kill 0' INT; \
		MODEL_PATH=$(MODEL_PATH) PYTHONPATH=src uv run --env-file .env python -m uvicorn interactors.api.app:app \
			--host $(HOST) --port $(PORT) --reload 2>&1 | sed 's/^/[api]     /' & \
		KAGGLE_REPO_URL=$(KAGGLE_REPO_URL) PYTHONPATH=src uv run python -m interactors.temporal.worker 2>&1 | sed 's/^/[worker]  /' & \
		(cd ui && npm run dev) 2>&1 | sed 's/^/[ui]      /' & \
		wait

serve: .venv ## Start the FastAPI server  (MODEL_PATH=... make serve)
	MODEL_PATH=$(MODEL_PATH) PYTHONPATH=src uv run --env-file .env python -m uvicorn interactors.api.app:app \
		--host $(HOST) --port $(PORT) --reload

test: .venv ## Run unit + integration tests (fast; excludes slow/e2e)
	uv run python -m pytest tests/unit/ tests/integration/ -m "not slow" -v

test-unit: .venv ## Run unit tests only
	uv run python -m pytest tests/unit/ -v

test-integration: .venv ## Run integration tests only (requires models/model.gguf)
	uv run python -m pytest tests/integration/ -v

test-e2e: .venv ## Run all e2e tests including slow training tests (cloud tests skip without credentials)
	uv run python -m pytest tests/e2e/ -v

smoke-test: smoke-test-k8s ## Run post-deploy smoke test against the live k8s cluster (alias for smoke-test-k8s)

smoke-test-k8s: ## Smoke test against k8s training backend (requires .env.smoke.k8s)
	@if [ ! -f .env.smoke.k8s ]; then \
		echo "ERROR: .env.smoke.k8s not found. Copy from env.smoke.k8s.example and fill in live credentials."; \
		exit 1; \
	fi
	set -a && . ./.env.smoke.k8s && set +a && REMOTE_BACKEND=k8s python3 scripts/smoke_test.py

smoke-test-kaggle: ## Smoke test against Kaggle training backend (requires .env.smoke.kaggle)
	@if [ ! -f .env.smoke.kaggle ]; then \
		echo "ERROR: .env.smoke.kaggle not found. Copy from env.smoke.kaggle.example and fill in live credentials."; \
		exit 1; \
	fi
	set -a && . ./.env.smoke.kaggle && set +a && REMOTE_BACKEND=kaggle python3 scripts/smoke_test.py

smoke-test-vastai: ## Smoke test against Vast.ai training backend (requires .env.smoke.vastai)
	@if [ ! -f .env.smoke.vastai ]; then \
		echo "ERROR: .env.smoke.vastai not found. Copy from env.smoke.vastai.example and fill in live credentials."; \
		exit 1; \
	fi
	set -a && . ./.env.smoke.vastai && set +a && REMOTE_BACKEND=vastai python3 scripts/smoke_test.py

smoke-test-runpod: ## Smoke test against RunPod training backend (requires .env.smoke.runpod)
	@if [ ! -f .env.smoke.runpod ]; then \
		echo "ERROR: .env.smoke.runpod not found. Copy from env.smoke.runpod.example and fill in live credentials."; \
		exit 1; \
	fi
	set -a && . ./.env.smoke.runpod && set +a && REMOTE_BACKEND=runpod python3 scripts/smoke_test.py

test-all: .venv ## Run all tests including slow integration tests
	uv run python -m pytest tests/ -v

data: ## Generate synthetic training + eval data  (DATA_DIR=... to override output path)
	PYTHONPATH=src uv run python src/interactors/cli/data/generate_dataset.py --data-dir $(DATA_DIR)

data-fast: ## Generate tiny dataset (20 train / 10 eval) into data/fast/
	PYTHONPATH=src uv run python src/interactors/cli/data/generate_dataset.py \
		--data-dir $(FAST_DATA_DIR) --train-size 20 --eval-size 10

train-fast: data-fast ## Smoke-test: tiny model + 20-example dataset + 1 training step  (FAST_MODEL=... to override)
	PYTHONPATH=src uv run python src/interactors/cli/training/train.py \
		--dry-run \
		--model $(FAST_MODEL) \
		--train-data $(FAST_DATA_DIR)/train.jsonl \
		--eval-data $(FAST_DATA_DIR)/eval.jsonl \
		--output-dir models/checkpoints-test

train: ## Fine-tune the model  (DRY_RUN=1 for smoke test, DATA_DIR/OUTPUT_DIR to override paths)
	PYTHONPATH=src uv run python src/interactors/cli/training/train.py \
		$(if $(DRY_RUN),--dry-run) \
		--train-data $(DATA_DIR)/train.jsonl \
		--eval-data $(DATA_DIR)/eval.jsonl \
		--output-dir $(OUTPUT_DIR) \
		--model $(MODEL)

evaluate: ## Evaluate HF checkpoint response rate  (CHECKPOINT=... to override)
	PYTHONPATH=src uv run python src/interactors/cli/model/evaluate.py \
		--checkpoint $(CHECKPOINT) --eval-data $(DATA_DIR)/eval.jsonl

evaluate-gguf: ## Evaluate quantised GGUF model  (MODEL_PATH=... to override)
	PYTHONPATH=src uv run python src/interactors/cli/model/evaluate.py \
		--model-path $(MODEL_PATH) --eval-data $(DATA_DIR)/eval.jsonl

setup-llama: ## Clone and build llama.cpp (required for make export)
	@if [ -d llama.cpp ]; then \
		echo "llama.cpp already exists, skipping clone."; \
	else \
		git clone https://github.com/ggerganov/llama.cpp.git llama.cpp; \
	fi
	cmake -B llama.cpp/build llama.cpp
	cmake --build llama.cpp/build --target llama-quantize --config Release -j$$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)
	@echo "\nllama.cpp ready — run 'make export' to convert your checkpoint."

export: ## Convert HF checkpoint → GGUF Q4_K_M  → models/model.gguf
	PYTHONPATH=src uv run python src/interactors/cli/model/export.py

evaluate-remote: ## Download checkpoint from remote and evaluate  (REMOTE_BACKEND / REMOTE_RUN_ID)
	REMOTE_BACKEND=$(REMOTE_BACKEND) REMOTE_RUN_ID=$(REMOTE_RUN_ID) \
	PYTHONPATH=src uv run python src/interactors/cli/model/evaluate.py \
		--eval-data $(DATA_DIR)/eval.jsonl

export-remote: ## Download checkpoint from remote and export to GGUF  (REMOTE_BACKEND / REMOTE_RUN_ID)
	REMOTE_BACKEND=$(REMOTE_BACKEND) REMOTE_RUN_ID=$(REMOTE_RUN_ID) \
	PYTHONPATH=src uv run python src/interactors/cli/model/export.py \
		--output $(MODEL_PATH)

evaluate-export-remote: ## Download, evaluate, then export in sequence  (REMOTE_BACKEND / REMOTE_RUN_ID)
	REMOTE_BACKEND=$(REMOTE_BACKEND) REMOTE_RUN_ID=$(REMOTE_RUN_ID) \
	PYTHONPATH=src uv run python src/interactors/cli/model/evaluate.py \
		--eval-data $(DATA_DIR)/eval.jsonl && \
	REMOTE_BACKEND=$(REMOTE_BACKEND) REMOTE_RUN_ID=$(REMOTE_RUN_ID) \
	PYTHONPATH=src uv run python src/interactors/cli/model/export.py \
		--output $(MODEL_PATH)

infer: ## Run a single inference from the CLI  (MODEL_PATH=... make infer)
	PYTHONPATH=src uv run python src/interactors/cli/model/infer.py --model-path $(MODEL_PATH) < $(or $(INPUT),/dev/stdin)

docker-build: ## Build the ARM64 Docker image  (IMAGE=... to override tag)
	docker buildx build --platform linux/arm64 -t $(IMAGE):latest --load .

docker-run: ## Run the image locally for smoke-testing  (MODEL_PATH/PORT to override)
	docker run --rm -p $(PORT):8000 \
		-v "$(PWD)/models:/app/models:ro" \
		-e MODEL_PATH=/app/models/model.gguf \
		$(IMAGE):latest

docker-export: ## Save the ARM64 image as a tarball for transfer to the RPi
	docker save $(IMAGE):latest | gzip > $(IMAGE).tar.gz
	@echo "Saved to $(IMAGE).tar.gz — transfer with: scp $(IMAGE).tar.gz pi@$(RPI_HOST):~/"

docker-deploy: docker-export ## Build, export, and copy the image to the RPi (RPI_HOST=... to override)
	scp $(IMAGE).tar.gz pi@$(RPI_HOST):~/
	ssh pi@$(RPI_HOST) "docker load -i ~/$(IMAGE).tar.gz && docker compose up -d"

temporal-up: ## Start Temporal server + web UI (localhost:8233)
	docker compose up temporal temporal-db temporal-ui -d

temporal-down: ## Stop Temporal server and worker
	docker compose down temporal temporal-ui temporal-db temporal-worker

temporal-worker: ## Run the Temporal activity worker locally  (requires Temporal server)
	KAGGLE_REPO_URL=$(KAGGLE_REPO_URL) PYTHONPATH=src uv run python -m interactors.temporal.worker

temporal-trigger-fast: ## Trigger a fast smoke-test pipeline via Temporal  (tiny model + 20 examples + 1 step, local backend)
	KAGGLE_REPO_URL=$(KAGGLE_REPO_URL) PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
		--experiment-name aipet-fast-test \
		--model $(FAST_MODEL) \
		--train-size 20 \
		--eval-size 10 \
		--dry-run \
		--remote-backend kaggle

temporal-trigger: ## Trigger a training pipeline workflow  (EXPERIMENT / EPOCHS / PATIENCE / REMOTE_BACKEND / MODEL / SKIP_GENERATE=1)
	KAGGLE_REPO_URL=$(KAGGLE_REPO_URL) PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
		--experiment-name $(EXPERIMENT) \
		--epochs $(EPOCHS) \
		--patience $(PATIENCE) \
		--remote-backend $(REMOTE_BACKEND) \
		--model $(MODEL) \
		$(if $(SKIP_GENERATE),--skip-generate)

kaggle-train: ## Trigger a Kaggle GPU training run  (EXPERIMENT / EPOCHS / PATIENCE / MODEL)
	PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
		--experiment-name $(EXPERIMENT) \
		--epochs $(EPOCHS) \
		--patience $(PATIENCE) \
		--remote-backend kaggle \
		--model $(MODEL) \
		$(if $(SKIP_GENERATE),--skip-generate)

vastai-train: ## Trigger a Vast.ai GPU training run  (EXPERIMENT / EPOCHS / PATIENCE / MODEL; requires AWS_S3_BUCKET + VAST_API_KEY)
	PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
		--experiment-name $(EXPERIMENT) \
		--epochs $(EPOCHS) \
		--patience $(PATIENCE) \
		--remote-backend vastai \
		--model $(MODEL) \
		$(if $(SKIP_GENERATE),--skip-generate)

runpod-train: ## Trigger a RunPod GPU training run  (EXPERIMENT / EPOCHS / PATIENCE / MODEL; requires AWS_S3_BUCKET + RUNPOD_API_KEY)
	PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
		--experiment-name $(EXPERIMENT) \
		--epochs $(EPOCHS) \
		--patience $(PATIENCE) \
		--remote-backend runpod \
		--model $(MODEL) \
		$(if $(SKIP_GENERATE),--skip-generate)

# Note: Colab training requires manual setup of a Colab notebook with the same codebase, plus Google OAuth credentials for Drive access. The `google-auth` target can be used to perform the one-time OAuth login and token caching on your local machine, which you can then copy to the Colab environment.
# Out of scope for now
# colab-train: ## Trigger a Google Colab training run  (EXPERIMENT / EPOCHS / PATIENCE / MODEL)
# 	PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
# 		--experiment-name $(EXPERIMENT) \
# 		--epochs $(EPOCHS) \
# 		--patience $(PATIENCE) \
# 		--remote-backend colab \
# 		--model $(MODEL) \
# 		$(if $(SKIP_GENERATE),--skip-generate)

# Out of scope for now
# google-auth: ## One-time Google OAuth login for Colab Drive access  (GOOGLE_OAUTH_CLIENT_SECRETS=path/to/client_secrets.json)
# 	PYTHONPATH=src uv run python src/interactors/cli/setup_google_auth.py \
# 		$(if $(GOOGLE_OAUTH_CLIENT_SECRETS),--client-secrets $(GOOGLE_OAUTH_CLIENT_SECRETS))

# Out of scope for now
# colab-train-fast: ## Trigger a fast smoke-test Colab run  (tiny model + 20 examples + 1 step)
# 	PYTHONPATH=src uv run python src/interactors/cli/training/trigger_training.py \
# 		--experiment-name aipet-colab-fast \
# 		--model $(FAST_MODEL) \
# 		--train-size 20 \
# 		--eval-size 10 \
# 		--dry-run \
# 		--remote-backend colab

kaggle-notebook-local: ## Simulate full Kaggle notebook locally: stage dataset then run all cells
	@echo "--- Staging dataset: build wheel + copy data ---"
	rm -rf /tmp/kaggle-sim/input/$(EXPERIMENT)-data
	mkdir -p /tmp/kaggle-sim/input/$(EXPERIMENT)-data
	uv build --wheel --out-dir /tmp/kaggle-sim/input/$(EXPERIMENT)-data 2>&1 | tail -1
	cp $(DATA_DIR)/train.jsonl $(DATA_DIR)/eval.jsonl /tmp/kaggle-sim/input/$(EXPERIMENT)-data/
	@echo "--- Running all notebook cells locally ---"
	EXPERIMENT=$(EXPERIMENT) MODEL=$(MODEL) \
	KAGGLE_INPUT_BASE=/tmp/kaggle-sim/input/$(EXPERIMENT)-data \
		uv run python src/interactors/cli/training/run_notebook_local.py
	@echo "--- Local Kaggle notebook simulation passed ---"

db-migrate: .venv ## Apply all pending Alembic migrations to data/aipet.db (auto-stamps pre-Alembic DBs)
	PYTHONPATH=src uv run python src/interactors/cli/db/db_migrate.py

db-revision: .venv ## Generate a new Alembic migration  (MSG="describe the change")
	PYTHONPATH=src uv run alembic revision --autogenerate -m "$(MSG)"

seed-models: ## Seed the database with default training model configurations
	PYTHONPATH=src uv run python -m interactors.cli.db.seed_models

upload-test-model: ## Compress and upload models/model.gguf to S3 as the CI test model  (MODEL_PATH=... to override)
	set -a && . ./.env && set +a && uv run python -m interactors.cli.model.upload_model \
		--model-path $(MODEL_PATH) \
		--s3-key models/test_model.gguf.gz

aws-env: ## Refresh AWS credentials in .env from the current AWS profile
	uv run scripts/update_aws_env.py

tf-setup: ## One-time bootstrap: create S3 state bucket + DynamoDB lock table, then migrate local state to S3
	set -a && . ./.env && set +a && \
	terraform -chdir=$(TF_BOOTSTRAP_DIR) init && \
	terraform -chdir=$(TF_BOOTSTRAP_DIR) apply && \
	terraform -chdir=$(TF_DIR) init -migrate-state

tf-init: ## Initialise Terraform working directory
	set -a && . ./.env && set +a && terraform -chdir=$(TF_DIR) init

# Terraform points DNS at the cluster's tunnel, so ask the cluster for its address
TUNNEL_IP = TF_VAR_vps_ip=$$(kubectl get configmap -n frp frp-server -o jsonpath='{.data.address}') && export TF_VAR_vps_ip

tf-plan: ## Preview infrastructure changes  (GITHUB_REPO=owner/repo to override)
	set -a && . ./.env && set +a && $(TUNNEL_IP) && terraform -chdir=$(TF_DIR) plan -var="github_repo=$(GITHUB_REPO)"

tf-apply: ## Apply infrastructure changes  (GITHUB_REPO=owner/repo to override)
	set -a && . ./.env && set +a && $(TUNNEL_IP) && terraform -chdir=$(TF_DIR) apply -var="github_repo=$(GITHUB_REPO)"

k8s-apply-secrets: ## Apply gitignored k8s secret files to the cluster  (KUBECONFIG to override)
	kubectl --kubeconfig $(KUBECONFIG) apply \
		-f infra/k8s/temporal/temporal-ui-auth.secret.yaml \
		-f infra/k8s/aipet-llm/aipet-secrets.secret.yaml

tf-deploy: tf-apply ## Apply infra then set AWS_ROLE_ARN secret on GitHub  (requires gh CLI)
	set -a && . ./.env && set +a && gh secret set AWS_ROLE_ARN \
		--repo $(GITHUB_REPO) \
		--body "$$(terraform -chdir=$(TF_DIR) output -raw github_actions_role_arn)"

tf-output: ## Print all Terraform outputs
	set -a && . ./.env && set +a && terraform -chdir=$(TF_DIR) output

set-kaggle-secrets: ## Push Kaggle training IAM credentials to GitHub secrets  (requires gh CLI + terraform apply)
	set -a && . ./.env && set +a && \
	gh secret set KAGGLE_AWS_ACCESS_KEY_ID \
		--repo $(GITHUB_REPO) \
		--body "$$(terraform -chdir=$(TF_DIR) output -raw kaggle_training_aws_access_key_id)" && \
	gh secret set KAGGLE_AWS_SECRET_ACCESS_KEY \
		--repo $(GITHUB_REPO) \
		--body "$$(terraform -chdir=$(TF_DIR) output -raw kaggle_training_aws_secret_access_key)"

request: ## Send a test /infer request to the running API server  (HOST/PORT to override)
	curl -s -X POST http://$(HOST):$(PORT)/infer \
		-H "Content-Type: application/json" \
		-d '{"scene":{"objects":[{"id":"bowl1","type":"bowl","distance":2.5},{"id":"toy1","type":"toy","distance":5.0},{"id":"bed1","type":"bed","distance":8.0}],"tick":42},"pet_stats":{"hunger":0.8,"boredom":0.3,"social":0.2,"toilet":0.1,"tiredness":0.2}}' \
		| python3 -m json.tool
