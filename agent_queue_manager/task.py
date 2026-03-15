"""
task.py — QueuedTask model for the agent queue manager.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    DEAD = "dead"
    SCHEDULED = "scheduled"
    CANCELLED = "cancelled"


class QueuedTask(BaseModel):
    """Represents a single task in the agent queue."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    payload: Any
    priority: int = Field(default=0, ge=0, description="Higher value = higher priority")
    retries: int = Field(default=0, ge=0)
    max_retries: int = Field(default=3, ge=0)
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    next_retry_at: datetime | None = Field(default=None)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)
    error: str | None = Field(default=None)
    tags: list[str] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    # ------------------------------------------------------------------ #
    # Comparisons — used by the priority queue heap                       #
    # ------------------------------------------------------------------ #

    def __lt__(self, other: "QueuedTask") -> bool:
        # Reverse order: higher priority value → dequeued first.
        # Tie-break by created_at so oldest task wins.
        if self.priority != other.priority:
            return self.priority > other.priority
        return self.created_at < other.created_at

    def __le__(self, other: "QueuedTask") -> bool:
        return self == other or self < other

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QueuedTask):
            return NotImplemented
        return self.id == other.id

    def __hash__(self) -> int:
        return hash(self.id)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @property
    def can_retry(self) -> bool:
        return self.retries < self.max_retries

    @property
    def wait_time_seconds(self) -> float | None:
        """Seconds between creation and when the task started running."""
        if self.started_at is None:
            return None
        return (self.started_at - self.created_at).total_seconds()

    @property
    def processing_time_seconds(self) -> float | None:
        """Seconds between start and completion."""
        if self.started_at is None or self.completed_at is None:
            return None
        return (self.completed_at - self.started_at).total_seconds()

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now(timezone.utc)

    def mark_completed(self) -> None:
        self.status = TaskStatus.COMPLETED
        self.completed_at = datetime.now(timezone.utc)

    def mark_failed(self, error: str, next_retry_at: datetime | None = None) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.retries += 1
        self.next_retry_at = next_retry_at
        self.completed_at = datetime.now(timezone.utc)

    def mark_dead(self, error: str) -> None:
        self.status = TaskStatus.DEAD
        self.error = error
        self.completed_at = datetime.now(timezone.utc)

    def reset_for_retry(self) -> None:
        """Prepare the task for re-queuing after a failure."""
        self.status = TaskStatus.PENDING
        self.started_at = None
        self.completed_at = None
        self.next_retry_at = None

    def __repr__(self) -> str:
        return (
            f"QueuedTask(id={self.id!r}, priority={self.priority}, "
            f"status={self.status.value!r}, retries={self.retries}/{self.max_retries})"
        )
