"""
dlq.py — DeadLetterQueue: stores tasks that have exhausted all retries.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

from .task import QueuedTask, TaskStatus


class DeadLetterEntry:
    """Wraps a dead task with metadata about why it failed."""

    __slots__ = ("task", "reason", "dead_at")

    def __init__(self, task: QueuedTask, reason: str) -> None:
        self.task = task
        self.reason = reason
        self.dead_at: datetime = datetime.now(timezone.utc)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task.id,
            "payload": self.task.payload,
            "priority": self.task.priority,
            "retries": self.task.retries,
            "max_retries": self.task.max_retries,
            "error": self.task.error,
            "reason": self.reason,
            "dead_at": self.dead_at.isoformat(),
            "created_at": self.task.created_at.isoformat(),
        }

    def __repr__(self) -> str:
        return f"DeadLetterEntry(task_id={self.task.id!r}, reason={self.reason!r})"


class DeadLetterQueue:
    """
    Stores tasks that have exhausted their retry budget.

    Provides inspection, manual retry, and purge operations.
    All public methods are thread-safe.
    """

    def __init__(self, name: str = "dlq", max_entries: int = 10_000) -> None:
        """
        Args:
            name:        Human-readable label for this DLQ.
            max_entries: Cap on stored entries (oldest evicted when exceeded).
        """
        self.name = name
        self.max_entries = max_entries

        self._entries: dict[str, DeadLetterEntry] = {}   # task_id → entry
        self._lock = threading.Lock()

        # Counters
        self._total_received: int = 0
        self._total_retried: int = 0
        self._total_purged: int = 0

    # ------------------------------------------------------------------ #
    # Core operations                                                      #
    # ------------------------------------------------------------------ #

    def add(self, task: QueuedTask, reason: str = "max retries exceeded") -> DeadLetterEntry:
        """
        Accept a dead task into the DLQ.

        Args:
            task:   The exhausted ``QueuedTask``.
            reason: Human-readable explanation.

        Returns:
            The created ``DeadLetterEntry``.
        """
        task.mark_dead(reason)
        entry = DeadLetterEntry(task=task, reason=reason)

        with self._lock:
            # Evict oldest entry if at capacity
            if len(self._entries) >= self.max_entries:
                oldest_id = next(iter(self._entries))
                del self._entries[oldest_id]

            self._entries[task.id] = entry
            self._total_received += 1

        return entry

    def get_all(self) -> list[DeadLetterEntry]:
        """Return all dead-letter entries, ordered oldest first."""
        with self._lock:
            return list(self._entries.values())

    def get(self, task_id: str) -> DeadLetterEntry | None:
        """Retrieve a single entry by task id."""
        with self._lock:
            return self._entries.get(task_id)

    def retry(self, task_id: str) -> QueuedTask | None:
        """
        Remove the entry from the DLQ and return a reset copy ready for
        re-queuing.  The caller is responsible for placing it back on a
        queue.

        Args:
            task_id: Id of the dead task to revive.

        Returns:
            A ``QueuedTask`` with ``status=PENDING`` and ``retries`` reset to
            ``0``, or ``None`` if the id is not found.
        """
        with self._lock:
            entry = self._entries.pop(task_id, None)
            if entry is None:
                return None
            self._total_retried += 1

        task = entry.task.model_copy(deep=True)
        task.retries = 0
        task.error = None
        task.reset_for_retry()
        return task

    def purge(self, before: datetime | None = None) -> int:
        """
        Remove entries from the DLQ.

        Args:
            before: If supplied, only remove entries that died before this
                    timestamp. If ``None``, all entries are removed.

        Returns:
            Number of entries removed.
        """
        with self._lock:
            if before is None:
                count = len(self._entries)
                self._entries.clear()
                self._total_purged += count
                return count

            to_delete = [
                tid for tid, e in self._entries.items() if e.dead_at < before
            ]
            for tid in to_delete:
                del self._entries[tid]
            self._total_purged += len(to_delete)
            return len(to_delete)

    def remove(self, task_id: str) -> bool:
        """Permanently remove one entry without retrying it."""
        with self._lock:
            if task_id in self._entries:
                del self._entries[task_id]
                self._total_purged += 1
                return True
            return False

    # ------------------------------------------------------------------ #
    # Stats / introspection                                                #
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Return a snapshot of DLQ metrics."""
        with self._lock:
            reasons: dict[str, int] = {}
            for e in self._entries.values():
                reasons[e.reason] = reasons.get(e.reason, 0) + 1

            return {
                "name": self.name,
                "current_size": len(self._entries),
                "max_entries": self.max_entries,
                "total_received": self._total_received,
                "total_retried": self._total_retried,
                "total_purged": self._total_purged,
                "failure_reasons": reasons,
            }

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._entries) == 0

    def __len__(self) -> int:
        return self.size()

    def __repr__(self) -> str:
        return f"DeadLetterQueue(name={self.name!r}, size={self.size()})"
