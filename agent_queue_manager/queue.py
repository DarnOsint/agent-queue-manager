"""
queue.py — AgentQueue: thread-safe priority queue for AI agent tasks.
"""

from __future__ import annotations

import heapq
import threading
from datetime import datetime, timezone
from typing import Any

from .task import QueuedTask, TaskStatus


class AgentQueue:
    """
    Thread-safe priority queue backed by a min-heap.

    Tasks with a higher ``priority`` value are dequeued first.
    Equal priorities are broken by ``created_at`` (oldest first).
    """

    def __init__(self, name: str = "default", maxsize: int = 0) -> None:
        """
        Args:
            name:    Human-readable label for this queue.
            maxsize: Maximum number of tasks allowed (0 = unlimited).
        """
        self.name = name
        self.maxsize = maxsize

        self._heap: list[QueuedTask] = []
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._task_index: dict[str, QueuedTask] = {}  # id → task

        # Metrics
        self._total_enqueued: int = 0
        self._total_dequeued: int = 0

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def enqueue(self, task: QueuedTask | Any, priority: int = 0) -> QueuedTask:
        """
        Add a task to the queue.

        Args:
            task:     A ``QueuedTask`` instance **or** any raw payload value.
                      If a raw payload is supplied a new ``QueuedTask`` is
                      created automatically.
            priority: Priority override when ``task`` is a raw payload.

        Returns:
            The ``QueuedTask`` that was enqueued.

        Raises:
            OverflowError: If the queue is at capacity (maxsize > 0).
            ValueError:    If the task id is already present in the queue.
        """
        if not isinstance(task, QueuedTask):
            task = QueuedTask(payload=task, priority=priority)

        with self._not_empty:
            if self.maxsize > 0 and len(self._heap) >= self.maxsize:
                raise OverflowError(
                    f"Queue '{self.name}' is at capacity ({self.maxsize})."
                )
            if task.id in self._task_index:
                raise ValueError(f"Task id '{task.id}' already exists in queue '{self.name}'.")

            heapq.heappush(self._heap, task)
            self._task_index[task.id] = task
            self._total_enqueued += 1
            task.status = TaskStatus.PENDING
            self._not_empty.notify()

        return task

    def dequeue(self, block: bool = True, timeout: float | None = None) -> QueuedTask:
        """
        Remove and return the highest-priority task.

        Args:
            block:   If ``True`` (default) block until a task is available.
            timeout: Maximum seconds to wait when blocking. ``None`` = forever.

        Returns:
            The next ``QueuedTask``.

        Raises:
            IndexError: If the queue is empty and ``block`` is ``False``, or
                        if the timeout expires.
        """
        with self._not_empty:
            if block:
                deadline = None
                if timeout is not None:
                    import time
                    deadline = time.monotonic() + timeout

                while not self._heap:
                    if deadline is not None:
                        import time
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise IndexError(f"Queue '{self.name}' is empty (timeout).")
                        self._not_empty.wait(remaining)
                    else:
                        self._not_empty.wait()
            else:
                if not self._heap:
                    raise IndexError(f"Queue '{self.name}' is empty.")

            task = heapq.heappop(self._heap)
            self._task_index.pop(task.id, None)
            self._total_dequeued += 1
            return task

    def peek(self) -> QueuedTask | None:
        """Return the highest-priority task without removing it."""
        with self._lock:
            return self._heap[0] if self._heap else None

    def size(self) -> int:
        """Return the current number of tasks in the queue."""
        with self._lock:
            return len(self._heap)

    def is_empty(self) -> bool:
        """Return ``True`` if the queue contains no tasks."""
        with self._lock:
            return len(self._heap) == 0

    def clear(self) -> int:
        """
        Remove all tasks from the queue.

        Returns:
            Number of tasks that were removed.
        """
        with self._not_empty:
            count = len(self._heap)
            self._heap.clear()
            self._task_index.clear()
            return count

    def get_task(self, task_id: str) -> QueuedTask | None:
        """Look up a task by id without removing it."""
        with self._lock:
            return self._task_index.get(task_id)

    def remove(self, task_id: str) -> bool:
        """
        Cancel and remove a specific task by id.

        Returns:
            ``True`` if the task was found and removed, ``False`` otherwise.
        """
        with self._not_empty:
            task = self._task_index.pop(task_id, None)
            if task is None:
                return False
            task.status = TaskStatus.CANCELLED
            self._heap.remove(task)
            heapq.heapify(self._heap)
            return True

    # ------------------------------------------------------------------ #
    # Metrics / introspection                                              #
    # ------------------------------------------------------------------ #

    def stats(self) -> dict:
        """Return a snapshot of queue metrics."""
        with self._lock:
            by_priority: dict[int, int] = {}
            for t in self._heap:
                by_priority[t.priority] = by_priority.get(t.priority, 0) + 1

            return {
                "name": self.name,
                "size": len(self._heap),
                "maxsize": self.maxsize,
                "total_enqueued": self._total_enqueued,
                "total_dequeued": self._total_dequeued,
                "tasks_by_priority": by_priority,
                "oldest_task_age_seconds": self._oldest_age(),
            }

    def _oldest_age(self) -> float | None:
        """Age in seconds of the oldest task still in the queue."""
        if not self._heap:
            return None
        now = datetime.now(timezone.utc)
        oldest = min(self._heap, key=lambda t: t.created_at)
        return (now - oldest.created_at).total_seconds()

    def __len__(self) -> int:
        return self.size()

    def __repr__(self) -> str:
        return f"AgentQueue(name={self.name!r}, size={self.size()}, maxsize={self.maxsize})"
