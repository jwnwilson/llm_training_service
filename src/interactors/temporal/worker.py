"""Temporal worker — registers all activities and the workflow, then polls for tasks."""

from __future__ import annotations

import asyncio
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

from temporalio.client import Client
from temporalio.worker import Worker

from interactors.temporal.activities import (
    configure_engine,
    configure_storage,
    create_inference_activity,
    evaluate_activity,
    export_activity,
    laya_eval_activity,
    fail_run_activity,
    finalise_run_activity,
    generate_dataset_activity,
    record_eval_result_activity,
    save_gguf_path_activity,
    train_activity,
    update_run_status_activity,
)
from interactors.temporal.workflows import EvaluateWorkflow, ExportWorkflow, TrainingPipelineWorkflow

TASK_QUEUE = "llm-api-training"


async def main() -> None:
    from adapters.database import init_db, make_engine

    engine = make_engine()
    init_db(engine)
    configure_engine(engine)

    if os.getenv("AWS_S3_BUCKET"):
        from adapters.storage.s3 import S3StorageAdapter
        configure_storage(S3StorageAdapter())
    else:
        from adapters.storage.local import LocalStorageAdapter
        configure_storage(LocalStorageAdapter())

    temporal_host = os.environ.get("TEMPORAL_HOST", "localhost:7233")
    client = await Client.connect(temporal_host)

    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[TrainingPipelineWorkflow, EvaluateWorkflow, ExportWorkflow],
        activities=[
            generate_dataset_activity,
            train_activity,
            evaluate_activity,
            export_activity,
            laya_eval_activity,
            fail_run_activity,
            finalise_run_activity,
            record_eval_result_activity,
            save_gguf_path_activity,
            update_run_status_activity,
            create_inference_activity,
        ],
    )

    log = logging.getLogger(__name__)
    log.info("Worker started — task_queue=%s  host=%s", TASK_QUEUE, temporal_host)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
