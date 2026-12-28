"""One background thread runs jobs in order, so two jobs never share the GPU."""
import logging
import queue
import threading
import time
from pathlib import Path

from backend.schemas import JobStatus
from reconstruction.pipeline import run_pipeline

log = logging.getLogger("splatforge")


def run_job(job: JobStatus, output_dir: Path, image_path: Path | None = None) -> None:
    started = time.perf_counter()
    job.status = "running"

    def on_stage(stage: str, progress: float) -> None:
        job.stage, job.progress = stage, progress

    try:
        artifact = run_pipeline(
            prompt=job.prompt,
            route=job.route,
            out_dir=output_dir / job.job_id,
            image_path=image_path,
            on_stage=on_stage,
        )
        job.asset_url = f"/output/{job.job_id}/{artifact.name}"
        job.ply_url = f"/output/{job.job_id}/{artifact.with_suffix('.ply').name}"
        job.size_bytes = artifact.stat().st_size
        job.seconds = round(time.perf_counter() - started, 2)
        job.stage, job.progress, job.status = None, 1.0, "completed"
    except Exception as exc:
        log.exception("job %s failed", job.job_id)
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = "failed"


class JobQueue:
    def __init__(self, output_dir: Path, max_size: int):
        self.output_dir = output_dir
        self.queue: queue.Queue = queue.Queue(maxsize=max_size)
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job: JobStatus, image_path: Path | None = None) -> None:
        self.queue.put_nowait((job, image_path))  # raises queue.Full

    def _loop(self) -> None:
        while True:
            job, image_path = self.queue.get()
            run_job(job, self.output_dir, image_path)
            self.queue.task_done()
