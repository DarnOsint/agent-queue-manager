"""
worker.py — QueueWorker: pulls tasks from an AgentQueue and executes them.

Features
--------
* Configurable retry back-off (exponential by default).
* Automatic routing to a DeadLetterQueue when retries are exhausted.
* Thread-safe stats collection.
* Graceful stop with optional drain.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .dlq import DeadLetterQueue
from .queue import AgentQueue
from .task import QueuedTask, TaskStatus

log = logging.getLogger(__name__)

HandlerFn = Callable[[QueuedTask], Any]


def _exponential_backoff(retries: int, base: float = 2.0, cap: float = 300.0) -> float:
    """Return seconds to wait before the *next* retry attempt."""
    return min(base ** retries, cap)


class WorkerStats:
    """Mutable stats bucket shared by a single worker."""

    def __init__(self) -> None:
        self.tasks_processed: int = 0
        self.tasks_succeeded: int = 0
        self.tasks_failed: int = 0
        self.tasks_dead: int = 0
        self.total_processing_time: float = 0.0
        self._lock = threading.Lock()

    def record_success(self, elapsed: float) -> None:
        with self._lock:
            self.tasks_processed += 1
            self.tasks_succeeded += 1
            self.total_processing_time += elapsed

    def record_failure(self, elapsed: float) -> None:
        with self._lock:
            self.tasks_processed += 1
            self.tasks_failed += 1
            self.total_processing_time += elapsed

    def record_dead(self) -> None:
        with self._lock:
            self.tasks_dead += 1

    @property
    def avg_processing_time(self) -> float:
        with self._lock:
            if self.tasks_processed == 0:
                return 0.0
            return self.total_processing_time / self.tasks_processed

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "tasks_processed": self.tasks_processed,
                "tasks_succeeded": self.tasks_succeeded,
                "tasks_failed": self.tasks_failed,
                "tasks_dead": self.tasks_dead,
                "avg_processing_time_seconds": round(self.avg_processing_time, 4),
            }


class QueueWorker:
    """
    A single worker thread that continuously pulls tasks from an
    ``AgentQueue`` and invokes a user-supplied handler.

    Args:
        name:         Display name (used in logs).
        dlq:          Optional ``DeadLetterQueue`` for exhausted tasks.
        backoff_fn:   Callable ``(retries: int) -> float`` seconds to delay
                      before re-queuing after a failure.
        poll_timeout: Seconds to wait on ``dequeue()`` before looping.
    """

    def __init__(
        self,
        name: str = "worker",
        dlq: DeadLetterQueue | None = None,
        backoff_fn: Callable[[int], float] = _exponential_backoff,
        poll_timeout: float = 1.0,
    ) -> None:
        self.name = name
        self.dlq = dlq
        self.backoff_fn = backoff_fn
        self.poll_timeout = poll_timeout

        self._queue: AgentQueue | None = None
        self._handler: HandlerFn | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._current_task: QueuedTask | None = None
        self._current_lock = threading.Lock()
        self._stats = WorkerStats()
        self._running = False

    # ------------------------------------------------------------------ #
    # Lifecycle                                                            #
    # ------------------------------------------------------------------ #

    def start(self, queue: AgentQueue, handler: HandlerFn) -> None:
        """
        Attach to ``queue`` and begin consuming tasks with ``handler``.

        Args:
            queue:   The ``AgentQueue`` to consume from.
            handler: Callable that accepts a ``QueuedTask`` and either returns
                     normally (success) or raises an exception (failure).
        """
        if self._running:
            raise RuntimeError(f"Worker '{self.name}' is already running.")

        self._queue = queue
        self._handler = handler
        self._stop_event.clear()
        self._running = True

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"QueueWorker-{self.name}",
            daemon=True,
        )
        self._thread.start()
        log.info("Worker '%s' started on queue '%s'.", self.name, queue.name)

    def stop(self, drain: bool = False, timeout: float = 10.0) -> None:
        """
        Signal the worker to stop.

        Args:
            drain:   If ``True``, wait for the queue to empty before stopping.
            timeout: Seconds to wait for the worker thread to join.
        """
        if not self._running:
            return

        if drain and self._queue is not None:
            log.info("Worker '%s' draining queue before stop…", self.name)
            while not self._queue.is_empty():
                time.sleep(0.05)

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

        self._running = False
        log.info("Worker '%s' stopped.", self.name)

    # ------------------------------------------------------------------ #
    # Stats / introspection                                                #
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Return a dict of processing metrics for this worker."""
        return {
            "worker": self.name,
            "running": self._running,
            "queue": self._queue.name if self._queue else None,
            **self._stats.snapshot(),
        }

    def get_current_task(self) -> QueuedTask | None:
        """Return the task currently being processed, or ``None``."""
        with self._current_lock:
            return self._current_task

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ #
    # Internal run loop                                                    #
    # ------------------------------------------------------------------ #

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task: QueuedTask | None = None
            try:
                task = self._queue.dequeue(block=True, timeout=self.poll_timeout)
            except IndexError:
                # Timeout — loop and check stop_event again.
                continue
            except Exception as exc:
                log.exception("Worker '%s': unexpected error dequeuing: %s", self.name, exc)
                continue

            self._process(task)

    def _process(self, task: QueuedTask) -> None:
        with self._current_lock:
            self._current_task = task

        task.mark_running()
        t_start = time.monotonic()

        try:
            assert self._handler is not None
            self._handler(task)
            elapsed = time.monotonic() - t_start
            task.mark_completed()
            self._stats.record_success(elapsed)
            log.debug(
                "Worker '%s': task %s completed in %.3fs.",
                self.name, task.id, elapsed,
            )

        except Exception as exc:
            elapsed = time.monotonic() - t_start
            error_msg = f"{type(exc).__name__}: {exc}"
            log.warning(
                "Worker '%s': task %s failed (%s). retries=%d/%d",
                self.name, task.id, error_msg, task.retries + 1, task.max_retries,
            )

            if task.can_retry:
                delay = self.backoff_fn(task.retries)
                next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay)
                task.mark_failed(error_msg, next_retry_at=next_retry_at)
                self._stats.record_failure(elapsed)
                # Wait the back-off period then re-enqueue
                time.sleep(delay)
                task.reset_for_retry()
                self._queue.enqueue(task)
                log.debug(
                    "Worker '%s': task %s re-queued (retry %d).",
                    self.name, task.id, task.retries,
                )
            else:
                task.mark_failed(error_msg)
                self._stats.record_failure(elapsed)
                self._stats.record_dead()
                if self.dlq is not None:
                    self.dlq.add(task, reason=error_msg)
                    log.warning(
                        "Worker '%s': task %s moved to DLQ (%s).",
                        self.name, task.id, error_msg,
                    )
                else:
                    log.error(
                        "Worker '%s': task %s exhausted retries, no DLQ configured.",
                        self.name, task.id,
                    )

        finally:
            with self._current_lock:
                self._current_task = None

    def __repr__(self) -> str:
        return f"QueueWorker(name={self.name!r}, running={self._running})"


# ---------------------------------------------------------------------------
# Worker Pool
# ---------------------------------------------------------------------------

class WorkerPool:
    """
    Manages a pool of ``QueueWorker`` instances all consuming from the same
    ``AgentQueue``.

    Args:
        size:         Number of worker threads.
        queue:        Shared ``AgentQueue``.
        handler:      Task handler callable.
        dlq:          Optional shared ``DeadLetterQueue``.
        backoff_fn:   Back-off strategy passed to each worker.
        poll_timeout: Dequeue poll interval passed to each worker.
    """

    def __init__(
        self,
        size: int,
        queue: AgentQueue,
        handler: HandlerFn,
        dlq: DeadLetterQueue | None = None,
        backoff_fn: Callable[[int], float] = _exponential_backoff,
        poll_timeout: float = 1.0,
    ) -> None:
        if size < 1:
            raise ValueError("WorkerPool size must be >= 1.")

        self.size = size
        self._queue = queue
        self._handler = handler
        self._dlq = dlq
        self._backoff_fn = backoff_fn
        self._poll_timeout = poll_timeout
        self._workers: list[QueueWorker] = []

    def start(self) -> None:
        """Spin up all workers."""
        if self._workers:
            raise RuntimeError("WorkerPool is already running.")

        for i in range(self.size):
            w = QueueWorker(
                name=f"{self._queue.name}-worker-{i}",
                dlq=self._dlq,
                backoff_fn=self._backoff_fn,
                poll_timeout=self._poll_timeout,
            )
            w.start(self._queue, self._handler)
            self._workers.append(w)

        log.info(
            "WorkerPool started %d workers on queue '%s'.",
            self.size, self._queue.name,
        )

    def stop(self, drain: bool = False, timeout: float = 10.0) -> None:
        """Stop all workers."""
        for w in self._workers:
            w.stop(drain=drain, timeout=timeout)
        self._workers.clear()
        log.info("WorkerPool on queue '%s' stopped.", self._queue.name)

    def get_stats(self) -> list[dict]:
        """Return stats for every worker in the pool."""
        return [w.get_stats() for w in self._workers]

    def get_current_tasks(self) -> list[QueuedTask | None]:
        """Return the task each worker is currently processing."""
        return [w.get_current_task() for w in self._workers]

    def __repr__(self) -> str:
        return (
            f"WorkerPool(size={self.size}, queue={self._queue.name!r}, "
            f"running={bool(self._workers)})"
        )
