"""
jobs.py: run inference in a background worker and report progress.

A scan takes from 20 seconds on a GPU to a few minutes on a CPU, too long to hold an HTTP
request open behind a spinner. Uploads are queued here instead; the browser
polls /api/progress/<id> and shows the real stage (loading, segmenting,
measuring, rendering).

One worker thread runs jobs in order, because the GPU can only fit one model
at a time on small cards. Job state lives in memory: after a restart, a case
that was still running is marked as failed when its progress page is next opened.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger("jobs")


@dataclass
class Job:
    upload_id: int
    mode: str                       # baseline | nnunet | both
    status: str = "queued"          # queued | running | done | error
    stage: str = "Waiting for the model to be free"
    fraction: float = 0.0
    error: Optional[str] = None
    started: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "upload_id": self.upload_id,
            "mode": self.mode,
            "status": self.status,
            "stage": self.stage,
            "fraction": round(self.fraction, 3),
            "error": self.error,
            "elapsed": round(time.time() - self.started, 1),
        }


class JobRunner:
    def __init__(self) -> None:
        self._jobs: dict[int, Job] = {}
        self._queue: "queue.Queue[tuple[Job, Callable]]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def submit(self, upload_id: int, mode: str, work: Callable[[Callable[[str, float], None]], None],
               run_inline: bool = False) -> Job:
        """
        Queue work(progress). The callable receives a progress(stage, fraction)
        function and is responsible for persisting its own results.
        """
        job = Job(upload_id=upload_id, mode=mode)
        with self._lock:
            self._jobs[upload_id] = job
        if run_inline:
            self._run(job, work)
        else:
            self._ensure_thread()
            self._queue.put((job, work))
        return job

    def get(self, upload_id: int) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(upload_id)

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="neura-jobs", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            job, work = self._queue.get()
            try:
                self._run(job, work)
            finally:
                self._queue.task_done()

    def _run(self, job: Job, work: Callable) -> None:
        job.status, job.started = "running", time.time()

        def progress(stage: str, fraction: float) -> None:
            job.stage, job.fraction = stage, max(job.fraction, min(fraction, 1.0))

        try:
            work(progress)
            job.status, job.stage, job.fraction = "done", "Finished", 1.0
        except Exception as exc:          # reported to the user on the progress page
            logger.exception("Job for upload %s failed", job.upload_id)
            job.status, job.error = "error", str(exc) or exc.__class__.__name__


runner = JobRunner()
